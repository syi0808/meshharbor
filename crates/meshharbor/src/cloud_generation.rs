//! Official hosted generation adapters. Only the engine handles credentials and signed URLs.

use std::{
    collections::BTreeMap,
    fs::{self, File},
    io::{self, Cursor, Read, Write},
    path::{Path, PathBuf},
    time::{Duration, SystemTime},
};

use axum::{
    Json,
    extract::{Path as RoutePath, State},
};
use base64::{Engine, engine::general_purpose::STANDARD};
use meshharbor_core::{
    Asset, AssetKind, CoreError, CoreResult, GenerationInput, GenerationInputMode,
    GenerationOptions, MAX_ASSET_BYTES, MAX_IMAGE_BYTES, MODEL_GENERATION_OPERATION, OperationCore,
    RuntimeDoctor, Store,
};
use reqwest::{Client, RequestBuilder, Response, StatusCode, Url, header, multipart, redirect};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::time::{Instant, sleep, timeout_at};

use crate::{
    cloud_catalog::{MODELS, Model, Options, Parameter, output_format},
    model_format::ModelFormat as OutputFormat,
    server::{ApiError, AppState, blocking},
};

mod collection;
pub(crate) use collection::recover;
use collection::{Attempt, Collection, primary_format};

const MAX_KEY_BYTES: usize = 512;
const MAX_API_BYTES: usize = 256 * 1024;
const POLL_LIMIT: Duration = Duration::from_secs(60 * 60);
const MAX_UNREADABLE_POLLS: usize = 5;
pub(crate) const CREDENTIALS_DIR: &str = "cloud-connections";

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub(crate) enum Provider {
    Tripo,
    Meshy,
}

impl Provider {
    const ALL: [Self; 2] = [Self::Tripo, Self::Meshy];

    pub(crate) fn any_connected(root: &Path) -> bool {
        Self::ALL
            .into_iter()
            .any(|provider| provider.connected(root))
    }

    fn name(self) -> &'static str {
        match self {
            Self::Tripo => "Tripo",
            Self::Meshy => "Meshy",
        }
    }

    fn from_path(path: &str) -> CoreResult<Self> {
        match path {
            "tripo" => Ok(Self::Tripo),
            "meshy" => Ok(Self::Meshy),
            _ => Err(CoreError::NotFound("Unknown cloud provider.".into())),
        }
    }

    fn base(self) -> &'static str {
        match self {
            Self::Tripo => "https://openapi.tripo3d.com/v3",
            Self::Meshy => "https://api.meshy.ai/openapi/v2",
        }
    }

    fn key_path(self, root: &Path) -> PathBuf {
        let file = match self {
            Self::Tripo => "tripo.key",
            Self::Meshy => "meshy.key",
        };
        root.join(CREDENTIALS_DIR).join(file)
    }

    fn connected(self, root: &Path) -> bool {
        matches!(self.read_key(root), Ok(Some(_)))
    }

    fn connection_status(self, root: &Path) -> CloudModel {
        let backend = match self {
            Self::Tripo => "tripo-h31",
            Self::Meshy => "meshy-75",
        };
        Model::for_backend(backend)
            .expect("default cloud model")
            .status(self.connected(root))
    }

    fn error(self, detail: &str) -> CoreError {
        CoreError::OperationUnavailable(format!("{}: {detail}", self.name()))
    }

    fn read_key(self, root: &Path) -> CoreResult<Option<header::HeaderValue>> {
        let file = match File::open(self.key_path(root)) {
            Ok(file) => file,
            Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
            Err(error) => return Err(error.into()),
        };
        let mut key = String::new();
        file.take(MAX_KEY_BYTES as u64 + 1)
            .read_to_string(&mut key)?;
        api_key(&key).map(Some)
    }

    fn save_key(self, root: &Path, key: &str) -> CoreResult<()> {
        let path = self.key_path(root);
        let parent = path
            .parent()
            .expect("provider keys have a parent directory");
        let mut directory = fs::DirBuilder::new();
        directory.recursive(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            directory.mode(0o700);
        }
        directory.create(parent)?;
        let mut file = tempfile::NamedTempFile::new_in(parent)?;
        file.write_all(key.as_bytes())?;
        file.as_file().sync_all()?;
        file.persist(path).map_err(|error| error.error)?;
        Ok(())
    }

    fn remove_key(self, root: &Path) -> CoreResult<()> {
        match fs::remove_file(self.key_path(root)) {
            Ok(()) => Ok(()),
            Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(()),
            Err(error) => Err(error.into()),
        }
    }
}

impl Model {
    fn status(&'static self, connected: bool) -> CloudModel {
        let parameters = [
            ("image", GenerationInputMode::Image),
            ("text", GenerationInputMode::Text),
        ]
        .into_iter()
        .filter(|(_, mode)| self.input_modes.contains(mode))
        .map(|(key, mode)| (key, self.fields(mode)))
        .collect();
        CloudModel {
            provider: self.provider,
            backend_id: &self.backend,
            model: &self.version,
            title: &self.title,
            input_modes: &self.input_modes,
            prompt_max_chars: self.prompt_max_chars,
            output_formats: &self.output_formats,
            parameters,
            connected,
        }
    }

    pub(crate) fn prepare(
        &self,
        core: &OperationCore,
        input: &GenerationInput,
        options: &GenerationOptions,
    ) -> CoreResult<CloudClient> {
        self.check_availability()?;
        if !self.input_modes.contains(&input.mode()) {
            return Err(CoreError::InvalidInput(format!(
                "{} only supports image input in MeshHarbor. For text, select another model.",
                self.title
            )));
        }
        let defaults = GenerationOptions::default();
        if options.seed != defaults.seed
            || options.resolution != defaults.resolution
            || options.texture_size != defaults.texture_size
            || options.target_faces != defaults.target_faces
            || options.target_vertices.is_some()
            || options.view_input.is_some()
        {
            return Err(CoreError::InvalidInput(
                "Use tuning for this cloud model's options. Local parameters and multiview are not supported.".into(),
            ));
        }
        self.validate_options(input.mode(), &options.tuning)?;
        match input {
            GenerationInput::Text { prompt }
                if prompt.trim().is_empty()
                    || prompt.contains('\0')
                    || prompt.trim().chars().count() > self.prompt_max_chars =>
            {
                return Err(CoreError::InvalidInput(format!(
                    "{} prompts must contain 1–{} characters and no NUL.",
                    self.provider.name(),
                    self.prompt_max_chars
                )));
            }
            GenerationInput::Image { asset_id } => {
                reference_asset(core.store(), asset_id)?;
            }
            GenerationInput::Text { .. } => {}
        }
        let key = self
            .provider
            .read_key(core.store().root())?
            .ok_or_else(|| {
                self.provider
                    .error("Connect an API key in Studio → Settings → Connections first.")
            })?;
        CloudClient::new(self.provider, key)
    }
}

#[derive(Serialize, JsonSchema)]
pub(crate) struct CloudModel {
    provider: Provider,
    backend_id: &'static str,
    model: &'static str,
    title: &'static str,
    input_modes: &'static [GenerationInputMode],
    prompt_max_chars: usize,
    output_formats: &'static [OutputFormat],
    parameters: BTreeMap<&'static str, &'static [Parameter]>,
    connected: bool,
}

#[derive(Serialize, JsonSchema)]
pub(crate) struct RuntimeReport {
    #[serde(flatten)]
    runtime: RuntimeDoctor,
    cloud_models: Vec<CloudModel>,
}

impl RuntimeReport {
    pub(crate) fn new(mut runtime: RuntimeDoctor, root: &Path) -> Self {
        let now = SystemTime::now();
        let cloud_models: Vec<_> = Provider::ALL
            .into_iter()
            .flat_map(|provider| {
                let connected = provider.connected(root);
                MODELS
                    .iter()
                    .filter(move |model| model.provider == provider && model.available_at(now))
                    .map(move |model| model.status(connected))
            })
            .collect();
        if cloud_models.iter().any(|model| model.connected)
            && !runtime
                .operations
                .iter()
                .any(|operation| operation == MODEL_GENERATION_OPERATION)
        {
            runtime.operations.push(MODEL_GENERATION_OPERATION.into());
        }
        Self {
            runtime,
            cloud_models,
        }
    }
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub(crate) struct Connect {
    api_key: String,
}

pub(crate) async fn connect(
    State(state): State<AppState>,
    RoutePath(provider): RoutePath<String>,
    Json(body): Json<Connect>,
) -> Result<Json<CloudModel>, ApiError> {
    let provider = Provider::from_path(&provider)?;
    let key = body.api_key.trim().to_owned();
    let client = CloudClient::new(provider, api_key(&key)?)?;
    client.verify_key().await?;
    let status = blocking(move || {
        let root = state.core.store().root();
        provider.save_key(root, &key)?;
        Ok(provider.connection_status(root))
    })
    .await?;
    Ok(Json(status))
}

pub(crate) async fn disconnect(
    State(state): State<AppState>,
    RoutePath(provider): RoutePath<String>,
) -> Result<Json<CloudModel>, ApiError> {
    let provider = Provider::from_path(&provider)?;
    let status = blocking(move || {
        let root = state.core.store().root();
        provider.remove_key(root)?;
        Ok(provider.connection_status(root))
    })
    .await?;
    Ok(Json(status))
}

fn api_key(key: &str) -> CoreResult<header::HeaderValue> {
    let invalid = || CoreError::InvalidInput("Enter a valid provider API key.".into());
    if key.is_empty()
        || key.len() > MAX_KEY_BYTES
        || !key.bytes().all(|byte| byte.is_ascii_graphic())
    {
        return Err(invalid());
    }
    let mut authorization =
        header::HeaderValue::from_str(&format!("Bearer {key}")).map_err(|_| invalid())?;
    authorization.set_sensitive(true);
    Ok(authorization)
}

fn reference_asset(store: &Store, id: &str) -> CoreResult<Asset> {
    let asset = store
        .get_asset(id)?
        .ok_or_else(|| CoreError::NotFound("Generation reference was not found.".into()))?;
    if asset.kind != AssetKind::Image {
        return Err(CoreError::InvalidInput(
            "Select an imported PNG or JPEG reference.".into(),
        ));
    }
    Ok(asset)
}

pub(crate) struct CloudClient {
    provider: Provider,
    client: Client,
    authorization: header::HeaderValue,
    base: String,
    #[cfg(test)]
    mock_origin: Option<String>,
}

impl CloudClient {
    fn new(provider: Provider, authorization: header::HeaderValue) -> CoreResult<Self> {
        let client = Client::builder()
            .redirect(redirect::Policy::none())
            .retry(reqwest::retry::never())
            .connect_timeout(Duration::from_secs(10))
            .timeout(Duration::from_secs(30))
            .build()
            .map_err(|_| provider.error("Could not initialize HTTPS."))?;
        Ok(Self {
            provider,
            client,
            authorization,
            base: provider.base().into(),
            #[cfg(test)]
            mock_origin: None,
        })
    }

    fn request(&self, method: reqwest::Method, path: &str) -> RequestBuilder {
        self.client
            .request(method, format!("{}{path}", self.base))
            .header(header::AUTHORIZATION, self.authorization.clone())
    }

    async fn verify_key(&self) -> CoreResult<()> {
        let path = match self.provider {
            Provider::Tripo => "/account/balance",
            Provider::Meshy => "/balance",
        };
        let response = self.send(self.request(reqwest::Method::GET, path)).await?;
        if self
            .json(response)
            .await?
            .get("balance")
            .and_then(Value::as_f64)
            .is_none()
        {
            return Err(self
                .provider
                .error("API key verification returned no balance."));
        }
        Ok(())
    }

    async fn send(&self, request: RequestBuilder) -> CoreResult<Response> {
        let response = request
            .send()
            .await
            .map_err(|_| self.provider.error("Connection failed or timed out."))?;
        if !response.status().is_success() {
            return Err(self.status_error(response.status()));
        }
        Ok(response)
    }

    fn status_error(&self, status: StatusCode) -> CoreError {
        self.provider.error(match status {
            StatusCode::UNAUTHORIZED | StatusCode::FORBIDDEN => {
                "Access denied. Check your API key and account permissions."
            }
            StatusCode::PAYMENT_REQUIRED => {
                "Insufficient credits or API access. Check your account."
            }
            StatusCode::TOO_MANY_REQUESTS => "Rate or pending-task limit reached.",
            StatusCode::BAD_REQUEST | StatusCode::UNPROCESSABLE_ENTITY => {
                "The provider rejected the generation settings or input."
            }
            StatusCode::NOT_FOUND => "The requested resource was not found or has expired.",
            _ => {
                return self
                    .provider
                    .error(&format!("Request failed (HTTP {status})."));
            }
        })
    }

    async fn json(&self, response: Response) -> CoreResult<Value> {
        self.decode_response(response, false).await
    }

    fn unknown_submission(&self) -> CoreError {
        self.provider.error(
            "Submission outcome is unknown. Check your provider dashboard before trying again.",
        )
    }

    async fn decode_response(&self, mut response: Response, submission: bool) -> CoreResult<Value> {
        // A successful HTTP status followed by a lost/malformed body may
        // already represent a paid task. Preserve explicit provider rejections.
        let unreadable = |error| {
            if submission {
                self.unknown_submission()
            } else {
                error
            }
        };
        // Meshy includes the submitted input in its task object, including our image data URI.
        let limit = match self.provider {
            Provider::Tripo => MAX_API_BYTES,
            Provider::Meshy => MAX_API_BYTES + MAX_IMAGE_BYTES.div_ceil(3) * 4,
        };
        let bytes = self
            .read_response(&mut response, limit)
            .await
            .map_err(unreadable)?;
        let payload: Value = serde_json::from_slice(&bytes)
            .map_err(|_| unreadable(self.provider.error("Unexpected API response.")))?;
        if self.provider == Provider::Tripo {
            return match payload["code"].as_i64() {
                Some(0) => Ok(payload["data"].clone()),
                Some(code) => Err(self.provider.error(&format!(
                    "API error {code}. Check your account or the provider dashboard."
                ))),
                None => Err(unreadable(self.provider.error("Unexpected API response."))),
            };
        }
        Ok(payload)
    }

    async fn read_response(&self, response: &mut Response, limit: usize) -> CoreResult<Vec<u8>> {
        let too_large = || {
            self.provider
                .error("The response exceeds the supported size.")
        };
        if response
            .content_length()
            .is_some_and(|size| size > limit as u64)
        {
            return Err(too_large());
        }
        let mut bytes = Vec::new();
        loop {
            let Some(chunk) = response.chunk().await.map_err(|_| {
                self.provider
                    .error("Response transfer failed or timed out.")
            })?
            else {
                return Ok(bytes);
            };
            if chunk.len() > limit - bytes.len() {
                return Err(too_large());
            }
            bytes.extend_from_slice(&chunk);
        }
    }

    async fn image_input(&self, bytes: Vec<u8>, extension: &str, mime: &str) -> CoreResult<String> {
        if self.provider == Provider::Meshy {
            return Ok(format!("data:{mime};base64,{}", STANDARD.encode(bytes)));
        }
        let part = multipart::Part::bytes(bytes)
            .file_name(format!("reference.{extension}"))
            .mime_str(mime)
            .map_err(|_| self.provider.error("Unsupported image format."))?;
        let response = self
            .send(
                self.request(reqwest::Method::POST, "/files")
                    .multipart(multipart::Form::new().part("file", part)),
            )
            .await?;
        let body = self.json(response).await?;
        body["file_token"]
            .as_str()
            .filter(|value| valid_id(value))
            .map(str::to_owned)
            .ok_or_else(|| self.provider.error("No valid image token was returned."))
    }

    async fn submit(
        &self,
        model: &str,
        input: &str,
        image: bool,
        options: &Options,
    ) -> CoreResult<(String, Option<Duration>)> {
        let (path, input_field) = match (self.provider, image) {
            (Provider::Tripo, true) => ("/generation/image-to-model", "input"),
            (Provider::Tripo, false) => ("/generation/text-to-model", "prompt"),
            (Provider::Meshy, true) => ("/image-to-3d", "image_url"),
            (Provider::Meshy, false) => ("/text-to-3d", "prompt"),
        };
        let format = output_format(options);
        let mut body = options.clone();
        body.remove("output_format");
        body.insert(input_field.into(), json!(input));
        match self.provider {
            Provider::Tripo => {
                body.insert("model".into(), json!(model));
                if requires_tripo_conversion(format, options) {
                    // Tripo recommends applying orientation at the last conversion step.
                    body.remove("export_orientation");
                }
                let textured = body
                    .entry("texture".into())
                    .or_insert(json!(true))
                    .as_bool()
                    == Some(true);
                // Tripo defaults PBR to true, which would force texture back on.
                body.entry("pbr".into()).or_insert(json!(textured));
                if body
                    .get("generate_parts")
                    .is_some_and(|value| value == true)
                {
                    body.remove("smart_low_poly");
                    body.remove("quad");
                }
            }
            Provider::Meshy => {
                body.insert("ai_model".into(), json!(model));
                let targets = if format == OutputFormat::Glb {
                    json!(["glb"])
                } else {
                    json!(["glb", format])
                };
                body.insert("target_formats".into(), targets);
                if body
                    .entry("should_texture".into())
                    .or_insert(json!(true))
                    .as_bool()
                    == Some(true)
                {
                    body.entry("texture_model".into())
                        .or_insert(json!("meshy-7"));
                }
            }
        }
        self.submit_task(path, &body).await
    }

    async fn submit_task(
        &self,
        path: &str,
        body: &Options,
    ) -> CoreResult<(String, Option<Duration>)> {
        let request = self.request(reqwest::Method::POST, path).json(body);
        // An ambiguous submission is never repeated: the provider may already have accepted it.
        let unknown = || self.unknown_submission();
        let response = request.send().await.map_err(|_| unknown())?;
        if response.status().is_server_error() || response.status() == StatusCode::REQUEST_TIMEOUT {
            return Err(unknown());
        }
        if !response.status().is_success() {
            return Err(self.status_error(response.status()));
        }
        let first_poll_delay = retry_after(&response);
        let payload = self.decode_response(response, true).await?;
        let field = if self.provider == Provider::Tripo {
            "task_id"
        } else {
            "id"
        };
        payload[field]
            .as_str()
            .filter(|value| valid_id(value))
            .map(|task_id| (task_id.to_owned(), first_poll_delay))
            .ok_or_else(unknown)
    }

    fn task_output(&self, mut body: Value, task_id: &str) -> CoreResult<Option<Value>> {
        let id_field = if self.provider == Provider::Tripo {
            "task_id"
        } else {
            "id"
        };
        if body[id_field].as_str() != Some(task_id) {
            return Err(self
                .provider
                .error("The provider returned a different or missing task ID."));
        }
        match (self.provider, body["status"].as_str()) {
            (Provider::Tripo, Some("success")) | (Provider::Meshy, Some("SUCCEEDED")) => {
                Ok(Some(body["output"].take()))
            }
            (Provider::Tripo, Some("failed" | "cancelled" | "banned" | "expired"))
            | (Provider::Meshy, Some("FAILED" | "CANCELED" | "CANCELLED")) => {
                Err(self.provider.error(
                    "The generation ended without a model. See the provider dashboard for details.",
                ))
            }
            (Provider::Tripo, Some(_)) | (Provider::Meshy, Some("PENDING" | "IN_PROGRESS")) => {
                Ok(None)
            }
            _ => Err(self.provider.error("Unexpected task status.")),
        }
    }

    fn download_url(&self, value: &Value) -> CoreResult<Url> {
        let url = value
            .as_str()
            .and_then(|value| Url::parse(value).ok())
            .ok_or_else(|| {
                self.provider
                    .error("The task did not return a download URL for the requested file.")
            })?;
        #[cfg(test)]
        if self.mock_origin.as_deref() == Some(url.origin().ascii_serialization().as_str()) {
            return Ok(url);
        }
        let trusted_host = match (self.provider, url.host_str()) {
            (Provider::Tripo, Some(host)) => {
                host.ends_with(".tripo3d.com") || host.ends_with(".tripo3d.ai")
            }
            (Provider::Meshy, Some("assets.meshy.ai")) => true,
            _ => false,
        };
        if url.scheme() != "https"
            || url.port().is_some()
            || !trusted_host
            || !url.username().is_empty()
            || url.password().is_some()
        {
            return Err(self
                .provider
                .error("The model download URL is not on a trusted provider host."));
        }
        Ok(url)
    }

    async fn poll(&self, task_id: &str, first_delay: Option<Duration>) -> CoreResult<Value> {
        let path = format!("/tasks/{task_id}");
        let deadline = Instant::now() + POLL_LIMIT;
        let default_delay = Duration::from_secs(if self.provider == Provider::Tripo {
            2
        } else {
            5
        });
        if let Some(delay) = first_delay {
            sleep(delay).await;
        }
        let mut unreadable = 0;
        loop {
            let request = self.request(reqwest::Method::GET, &path);
            let response = timeout_at(deadline, request.send()).await.map_err(|_| {
                self.provider.error(
                    "Timed out waiting for the task. It may still be running on the provider.",
                )
            })?;
            let mut delay = default_delay;
            if let Ok(response) = response {
                delay = retry_after(&response).unwrap_or(default_delay);
                if response.status().is_success() {
                    // A read is safe to repeat. One dropped or truncated body must
                    // not fail a task that is already paid for.
                    match self.json(response).await {
                        Ok(body) => {
                            unreadable = 0;
                            if let Some(output) = self.task_output(body, task_id)? {
                                return Ok(output);
                            }
                        }
                        Err(error) => {
                            unreadable += 1;
                            if unreadable == MAX_UNREADABLE_POLLS {
                                return Err(error);
                            }
                        }
                    }
                } else if response.status() != StatusCode::TOO_MANY_REQUESTS
                    && !response.status().is_server_error()
                {
                    return Err(self.status_error(response.status()));
                }
            }
            let wake = (Instant::now() + delay).min(deadline);
            tokio::time::sleep_until(wake).await;
        }
    }

    async fn download(&self, url: Url, limit: usize) -> CoreResult<Vec<u8>> {
        // Never attach provider credentials to signed storage URLs.
        let mut response = self
            .send(self.client.get(url).timeout(Duration::from_secs(180)))
            .await?;
        let bytes = self.read_response(&mut response, limit).await?;
        if bytes.is_empty() {
            return Err(self.provider.error("The provider returned an empty file."));
        }
        Ok(bytes)
    }

    async fn meshy_export(
        &self,
        output: &Value,
        format: OutputFormat,
        limit: usize,
    ) -> CoreResult<Vec<u8>> {
        let urls = &output["model_urls"];
        let url = self.download_url(&urls[format.extension()])?;
        if format != OutputFormat::Obj || urls["mtl"].is_null() {
            return self.download(url, limit).await;
        }

        // Meshy delivers OBJ materials and texture maps as separate signed files.
        let mtl = self.download_url(&urls["mtl"])?;
        let mut files = BTreeMap::new();
        for url in std::iter::once(url).chain(std::iter::once(mtl)).chain(
            output["texture_urls"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(Value::as_object)
                .flat_map(|maps| maps.values())
                .filter(|url| !url.is_null())
                .map(|url| self.download_url(url))
                .collect::<CoreResult<Vec<_>>>()?,
        ) {
            let name = url
                .path_segments()
                .and_then(|mut segments| segments.next_back())
                .filter(|name| {
                    !name.is_empty()
                        && !matches!(*name, "." | "..")
                        && name.bytes().all(|byte| {
                            byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'-' | b'_')
                        })
                })
                .ok_or_else(|| {
                    self.provider
                        .error("The OBJ package contains an unsupported file name.")
                })?;
            if let Some(previous) = files.insert(name.to_owned(), url.clone())
                && previous.path() != url.path()
            {
                return Err(self
                    .provider
                    .error("The OBJ package contains duplicate file names."));
            }
        }
        let mut archive = zip::ZipWriter::new(Cursor::new(Vec::new()));
        let mut remaining = limit;
        for (name, url) in files {
            let bytes = self.download(url, remaining).await?;
            remaining -= bytes.len();
            archive
                .start_file(name, zip::write::SimpleFileOptions::default())
                .map_err(io::Error::other)?;
            archive.write_all(&bytes)?;
        }
        let bytes = archive.finish().map_err(io::Error::other)?.into_inner();
        if bytes.len() > limit {
            return Err(self
                .provider
                .error("The OBJ package exceeds the supported size."));
        }
        Ok(bytes)
    }

    async fn check_connection(&self, core: &OperationCore) -> CoreResult<()> {
        let (core, provider) = (core.clone(), self.provider);
        let saved = blocking(move || provider.read_key(core.store().root())).await?;
        if saved.as_ref() != Some(&self.authorization) {
            return Err(self.provider.error(
                "The connection changed after this job was queued. Select the model and start again.",
            ));
        }
        Ok(())
    }

    pub(crate) async fn run(
        self,
        core: &OperationCore,
        job_id: &str,
        model: &Model,
        input: &GenerationInput,
        options: &Options,
    ) -> CoreResult<Value> {
        let started = Instant::now();
        let primary_format = primary_format(self.provider, options);
        check_cancellation(core, job_id).await?;
        model.check_availability()?;
        self.check_connection(core).await?;
        let (provider_input, name) = match input {
            GenerationInput::Text { prompt } => (
                prompt.trim().to_owned(),
                meshharbor_core::output_filename(
                    &model.backend,
                    "generated",
                    primary_format.extension(),
                )?,
            ),
            GenerationInput::Image { asset_id } => {
                set_stage(core, job_id, "prepare_references").await?;
                let source_id = asset_id.clone();
                let image_core = core.clone();
                let (asset, bytes, extension) = blocking(move || {
                    let asset = reference_asset(image_core.store(), &source_id)?;
                    let (bytes, extension) = image_core.read_generation_reference(&asset)?;
                    Ok((asset, bytes, extension))
                })
                .await?;
                check_cancellation(core, job_id).await?;
                let name = meshharbor_core::output_filename(
                    &asset.name,
                    "generated",
                    primary_format.extension(),
                )?;
                set_stage(core, job_id, "send_cloud_reference").await?;
                let data = self.image_input(bytes, extension, &asset.mime_type).await?;
                (data, name)
            }
        };
        check_cancellation(core, job_id).await?;
        model.check_availability()?;
        self.check_connection(core).await?;
        set_stage(core, job_id, "submit_cloud_task").await?;
        let (task_id, poll_delay) = self
            .submit(
                &model.version,
                &provider_input,
                input.asset_id().is_some(),
                options,
            )
            .await?;
        let accepted = task_id.clone();
        if let Err(error) = stored(core, job_id, move |store, job| {
            store.record_cloud_generation_task(job, &accepted)
        })
        .await
        {
            // The task is already paid for and nothing else remembers its ID.
            // It is not a secret; also log it in case the job cannot be updated.
            let lost = self.provider.error(&format!(
                "Task {task_id} was accepted, but MeshHarbor could not save its ID ({error}). Collect the model from the provider dashboard before generating again."
            ));
            tracing::error!(job = job_id, "{lost}");
            return Err(lost);
        }
        drop(provider_input);
        Collection {
            core,
            job: job_id,
            model,
            options,
            source: input.asset_id(),
            task: &task_id,
            name,
            conversion: None,
        }
        .collect(&self, Attempt::Submitted(poll_delay), started)
        .await
    }
}

fn native_tripo_fbx(format: OutputFormat, options: &Options) -> bool {
    format == OutputFormat::Fbx && options.get("quad").and_then(Value::as_bool) == Some(true)
}

fn requires_tripo_conversion(format: OutputFormat, options: &Options) -> bool {
    format != OutputFormat::Glb && !native_tripo_fbx(format, options)
}

fn valid_id(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= 128
        && value
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_'))
}

fn retry_after(response: &Response) -> Option<Duration> {
    let header = response.headers().get(header::RETRY_AFTER)?;
    let seconds = header.to_str().ok()?.parse::<u64>().ok()?;
    Some(Duration::from_secs(seconds.clamp(1, POLL_LIMIT.as_secs())))
}

/// Use the store from the async worker without blocking other requests.
async fn stored<T: Send + 'static>(
    core: &OperationCore,
    job_id: &str,
    work: impl FnOnce(&Store, &str) -> CoreResult<T> + Send + 'static,
) -> CoreResult<T> {
    let (core, job_id) = (core.clone(), job_id.to_owned());
    blocking(move || work(core.store(), &job_id)).await
}

async fn set_stage(core: &OperationCore, job_id: &str, stage: &'static str) -> CoreResult<()> {
    stored(core, job_id, move |store, job| {
        store.update_running_job_stage(job, stage)
    })
    .await
}

async fn check_cancellation(core: &OperationCore, job_id: &str) -> CoreResult<()> {
    stored(core, job_id, ensure_active).await
}

fn ensure_active(store: &Store, job_id: &str) -> CoreResult<()> {
    if store.job_cancellation_requested(job_id)? {
        return Err(CoreError::Cancelled);
    }
    Ok(())
}

async fn while_active<T>(
    core: &OperationCore,
    job_id: &str,
    work: impl Future<Output = CoreResult<T>>,
) -> CoreResult<T> {
    check_cancellation(core, job_id).await?;
    tokio::pin!(work);
    loop {
        tokio::select! {
            result = &mut work => return result,
            () = sleep(Duration::from_secs(1)) => check_cancellation(core, job_id).await?,
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };

    use axum::{
        Router,
        body::{Body, to_bytes},
        extract::Request,
        response::{IntoResponse, Response as AxumResponse},
    };
    use meshharbor_core::JobState;
    use tokio::net::TcpListener;
    use tower::ServiceExt;

    use super::*;
    use crate::job_scheduler::JobScheduler;
    use crate::tests::{minimal_png, minimal_triangle_glb};

    const KEY: &str = "test-provider-key";
    const TASK_ID: &str = "provider-task-123";
    const CONVERT_ID: &str = "provider-convert-123";
    const PROMPT: &str = "A blue ceramic cup";
    const FBX: &[u8] = b"; FBX 7.4.0 project file\nFBXHeaderExtension: {\n\tFBXVersion: 7400\n}\n";
    const OBJ: &[u8] = b"mtllib signed.mtl\nv 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n";
    const MTL: &[u8] = b"newmtl material\nmap_Kd texture_0.png\n";

    #[tokio::test]
    async fn unreadable_paid_response_is_ambiguous_but_explicit_rejection_is_not() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let mut client = CloudClient::new(Provider::Tripo, api_key(KEY).unwrap()).unwrap();
        client.base = format!("http://{}", listener.local_addr().unwrap());
        let server = Router::new()
            .route("/bad", axum::routing::post(|| async { "{" }))
            .route(
                "/reject",
                axum::routing::post(|| async { Json(json!({"code":1001})) }),
            );
        let server = tokio::spawn(async move { axum::serve(listener, server).await.unwrap() });
        for (path, expected) in [
            ("/bad", "outcome is unknown"),
            ("/reject", "API error 1001"),
        ] {
            let err = client.submit_task(path, &Options::new()).await.unwrap_err();
            assert!(err.to_string().contains(expected), "{err}");
        }
        server.abort();
    }

    #[tokio::test]
    async fn polling_survives_a_damaged_response_but_reports_a_persistent_one() {
        for (damaged, expected_polls) in [(1, 2), (usize::MAX, MAX_UNREADABLE_POLLS)] {
            let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let mut client = CloudClient::new(Provider::Meshy, api_key(KEY).unwrap()).unwrap();
            client.base = format!("http://{}", listener.local_addr().unwrap());
            let polls = Arc::new(AtomicUsize::new(0));
            let count = polls.clone();
            let server = Router::new().route(
                "/tasks/{id}",
                axum::routing::get(move || {
                    let poll = count.fetch_add(1, Ordering::Relaxed);
                    async move {
                        let body = if poll < damaged {
                            "{\"id\":\"provider-task".to_owned()
                        } else {
                            json!({"id":TASK_ID,"status":"SUCCEEDED","output":{"ok":true}})
                                .to_string()
                        };
                        // Keep the test fast; the default delay is five seconds.
                        ([(header::RETRY_AFTER, "1")], body)
                    }
                }),
            );
            let server = tokio::spawn(async move { axum::serve(listener, server).await.unwrap() });
            let result = client.poll(TASK_ID, None).await;
            assert_eq!(result.is_ok(), damaged == 1, "{result:?}");
            assert_eq!(polls.load(Ordering::Relaxed), expected_polls);
            server.abort();
        }
    }

    #[tokio::test]
    async fn a_paid_task_id_that_cannot_be_saved_is_shown_to_the_user() {
        let root = tempfile::tempdir().unwrap();
        let core = OperationCore::open(root.path()).unwrap();
        let model = Model::for_backend("tripo-h35").unwrap();
        model.provider.save_key(root.path(), KEY).unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let origin = format!("http://{}", listener.local_addr().unwrap());
        let mut client = CloudClient::new(model.provider, api_key(KEY).unwrap()).unwrap();
        client.base = origin;
        let server = Router::new().route(
            "/generation/text-to-model",
            axum::routing::post(|| async { Json(json!({"code":0,"data":{"task_id":TASK_ID}})) }),
        );
        let server = tokio::spawn(async move { axum::serve(listener, server).await.unwrap() });
        let job = core
            .store()
            .create_running_job(
                MODEL_GENERATION_OPERATION,
                None,
                &json!({"provider":"tripo"}),
            )
            .unwrap();
        // A task is already recorded, so saving this one is refused.
        core.store()
            .record_cloud_generation_task(&job.id, "earlier-task")
            .unwrap();
        let input = GenerationInput::Text {
            prompt: PROMPT.into(),
        };
        let error = client
            .run(&core, &job.id, model, &input, &Options::new())
            .await
            .unwrap_err()
            .to_string();
        assert!(error.contains(TASK_ID), "{error}");
        assert!(error.contains("before generating again"), "{error}");
        assert!(!error.contains(KEY) && !error.contains(PROMPT));
        server.abort();
    }

    #[derive(Clone)]
    struct MockProvider {
        model: &'static Model,
        options: Options,
        origin: String,
        image: bool,
        submissions: Arc<AtomicUsize>,
        polls: Arc<AtomicUsize>,
    }

    impl MockProvider {
        fn payload(&self, data: Value) -> AxumResponse {
            let body = match self.model.provider {
                Provider::Tripo => json!({"code": 0, "data": data}),
                Provider::Meshy => data,
            };
            Json(body).into_response()
        }
    }

    async fn mock_provider(State(mock): State<MockProvider>, request: Request) -> AxumResponse {
        let path = request.uri().path().to_owned();
        let provider = mock.model.provider;
        let format = output_format(&mock.options);
        let needs_conversion =
            provider == Provider::Tripo && requires_tripo_conversion(format, &mock.options);
        let native_fbx = provider == Provider::Tripo && native_tripo_fbx(format, &mock.options);
        if path.starts_with("/signed.") || path == "/texture_0.png" {
            assert!(!request.headers().contains_key(header::AUTHORIZATION));
            return match path.as_str() {
                "/signed.glb" => minimal_triangle_glb().into_response(),
                "/signed.fbx" => FBX.into_response(),
                "/signed.obj" => OBJ.into_response(),
                "/signed.mtl" => MTL.into_response(),
                "/texture_0.png" => minimal_png().into_response(),
                _ => StatusCode::NOT_FOUND.into_response(),
            };
        }
        assert_eq!(
            request.headers()[header::AUTHORIZATION],
            format!("Bearer {KEY}")
        );
        match path.as_str() {
            "/v3/account/balance" | "/openapi/v2/balance" => mock.payload(json!({"balance": 100})),
            "/v3/files" => {
                assert!(mock.image);
                assert_eq!(request.method(), reqwest::Method::POST);
                assert!(
                    request.headers()[header::CONTENT_TYPE]
                        .to_str()
                        .unwrap()
                        .starts_with("multipart/form-data;")
                );
                let bytes = to_bytes(request.into_body(), 8192).await.unwrap();
                assert!(
                    bytes
                        .windows(minimal_png().len())
                        .any(|window| window == minimal_png())
                );
                assert!(
                    String::from_utf8_lossy(&bytes)
                        .contains("name=\"file\"; filename=\"reference.png\"")
                );
                mock.payload(json!({"file_token": "file_123"}))
            }
            "/v3/generation/image-to-model"
            | "/v3/generation/text-to-model"
            | "/openapi/v2/image-to-3d"
            | "/openapi/v2/text-to-3d" => {
                assert_eq!(request.method(), reqwest::Method::POST);
                assert_eq!(mock.submissions.fetch_add(1, Ordering::Relaxed), 0);
                let bytes = to_bytes(request.into_body(), 8192).await.unwrap();
                let json: Value = serde_json::from_slice(&bytes).unwrap();
                assert!(json.get("output_format").is_none());
                for (field, value) in &mock.options {
                    if field == "output_format" || needs_conversion && field == "export_orientation" {
                        assert!(json.get(field).is_none());
                        continue;
                    }
                    assert_eq!(&json[field], value, "{field}");
                }
                if mock.image {
                    assert!(path.contains("image-to-"));
                    if provider == Provider::Tripo {
                        assert_eq!(json["input"], "file_123");
                    } else {
                        let encoded = json["image_url"]
                            .as_str()
                            .unwrap()
                            .strip_prefix("data:image/png;base64,")
                            .unwrap();
                        assert_eq!(STANDARD.decode(encoded).unwrap(), minimal_png());
                    }
                } else {
                    assert!(path.contains("text-to-"));
                    assert_eq!(json["prompt"], PROMPT);
                }
                if provider == Provider::Tripo {
                    assert_eq!(json["model"], mock.model.version);
                    assert_eq!(json.get("quad").and_then(Value::as_bool) == Some(true), native_fbx);
                    if mock.options.get("texture") == Some(&json!(false)) {
                        assert_eq!(json["pbr"], false);
                    }
                    mock.payload(json!({"task_id": TASK_ID}))
                } else {
                    assert_eq!(json["ai_model"], mock.model.version);
                    if mock.options.get("should_texture") == Some(&json!(false)) {
                        assert!(json.get("texture_model").is_none());
                    } else if !mock.options.contains_key("texture_model") {
                        assert_eq!(json["texture_model"], "meshy-7");
                    }
                    let expected = if format == OutputFormat::Glb { json!(["glb"]) } else { json!(["glb", format]) };
                    assert_eq!(json["target_formats"], expected);
                    assert!(json.get("mode").is_none());
                    mock.payload(json!({"id": TASK_ID}))
                }
            }
            "/v3/models/convert" => {
                assert!(needs_conversion);
                assert_eq!(request.method(), reqwest::Method::POST);
                let bytes = to_bytes(request.into_body(), 8192).await.unwrap();
                let body: Value = serde_json::from_slice(&bytes).unwrap();
                assert_eq!(body, json!({"input":TASK_ID,"format":"FBX","export_orientation":"-y"}));
                mock.payload(json!({"task_id": CONVERT_ID}))
            }
            "/v3/tasks/provider-convert-123" => mock.payload(json!({
                "task_id":CONVERT_ID,"status":"success","output":{"model_url":format!("{}/signed.fbx?signature=test", mock.origin)}
            })),
            "/v3/tasks/provider-task-123" | "/openapi/v2/tasks/provider-task-123" => {
                let poll = mock.polls.fetch_add(1, Ordering::Relaxed);
                if mock.image
                    && matches!(mock.model.backend.as_str(), "tripo-h31" | "meshy-75")
                    && poll == 0
                {
                    return (StatusCode::TOO_MANY_REQUESTS, [(header::RETRY_AFTER, "1")])
                        .into_response();
                }
                let url = format!("{}/signed.glb?signature=test", mock.origin);
                if provider == Provider::Tripo {
                    let url = if native_fbx { format!("{}/signed.fbx?signature=test", mock.origin) } else { url };
                    mock.payload(
                        json!({"task_id":TASK_ID,"status":"success","output":{"model_url":url}}),
                    )
                } else {
                    let mut output = json!({"model_urls":{"glb":url}});
                    if format != OutputFormat::Glb {
                        let extension = format.extension();
                        output["model_urls"][extension] = json!(format!("{}/signed.{extension}?signature=test", mock.origin));
                    }
                    if format == OutputFormat::Obj {
                        output["model_urls"]["mtl"] = json!(format!("{}/signed.mtl?signature=test", mock.origin));
                        output["texture_urls"] = json!([{"base_color":format!("{}/texture_0.png?signature=test", mock.origin)}]);
                    }
                    mock.payload(json!({"id":TASK_ID,"status":"SUCCEEDED","output":output}))
                }
            }
            _ => StatusCode::NOT_FOUND.into_response(),
        }
    }

    #[tokio::test]
    async fn all_available_models_generate_assets_for_their_advertised_inputs() {
        for model in MODELS
            .iter()
            .filter(|model| model.available_at(SystemTime::now()))
        {
            for &mode in &model.input_modes {
                let root = tempfile::tempdir().unwrap();
                let core = OperationCore::open(root.path()).unwrap();
                let imported = core
                    .import_asset(&format!("{}.png", "장".repeat(78)), &minimal_png())
                    .unwrap();
                for provider in Provider::ALL {
                    provider.save_key(root.path(), KEY).unwrap();
                }
                let input = match mode {
                    GenerationInputMode::Image => GenerationInput::Image {
                        asset_id: imported.id.clone(),
                    },
                    GenerationInputMode::Text => GenerationInput::Text {
                        prompt: PROMPT.into(),
                    },
                };
                let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
                let origin = format!("http://{}", listener.local_addr().unwrap());
                let tuning = serde_json::from_value::<Options>(match (model.backend.as_str(), mode) {
                    ("tripo-h35", GenerationInputMode::Text) => json!({"output_format":"fbx","export_orientation":"-y"}),
                    ("tripo-h35", _) => json!({"upscale":true, "geometry_quality":"detailed", "face_limit":4000000}),
                    ("tripo-h31", GenerationInputMode::Text) => json!({"negative_prompt":"No handles", "model_seed":123}),
                    ("tripo-h30", GenerationInputMode::Text) => json!({"texture":false,"generate_parts":true}),
                    ("tripo-p1", _) => json!({"texture":false, "face_limit":4000}),
                    ("tripo-p2", GenerationInputMode::Text) => json!({"output_format":"fbx","quad":true,"face_limit":25000}),
                    ("meshy-75", GenerationInputMode::Text) => json!({"output_format":"fbx"}),
                    ("meshy-75", _) => json!({"geometry_resolution":"4k", "texture_resolution":"8k"}),
                    ("meshy-6-lite", _) => json!({"should_texture":false}),
                    ("meshy-t25", GenerationInputMode::Image) => json!({"output_format":"obj", "texture_model":"meshy-n1", "auto_polycount":true}),
                    _ => json!({}),
                }).unwrap();
                let mock = MockProvider {
                    model,
                    options: tuning.clone(),
                    origin: origin.clone(),
                    image: input.asset_id().is_some(),
                    submissions: Arc::new(AtomicUsize::new(0)),
                    polls: Arc::new(AtomicUsize::new(0)),
                };
                let server = Router::new()
                    .fallback(mock_provider)
                    .with_state(mock.clone());
                let server =
                    tokio::spawn(async move { axum::serve(listener, server).await.unwrap() });
                let options = GenerationOptions {
                    backend_id: model.backend.clone(),
                    tuning,
                    ..Default::default()
                };
                let mut client = model.prepare(&core, &input, &options).unwrap();
                let base_path = match model.provider {
                    Provider::Tripo => "/v3",
                    Provider::Meshy => "/openapi/v2",
                };
                client.base = format!("{origin}{base_path}");
                client.mock_origin = Some(origin);
                client.verify_key().await.unwrap();
                let job = core.store().create_running_job(MODEL_GENERATION_OPERATION, input.asset_id(), &json!({
                    "backend_id": model.backend, "provider": model.provider, "input_mode": input.mode(),
                })).unwrap();
                let result = client
                    .run(&core, &job.id, model, &input, &options.tuning)
                    .await
                    .unwrap();
                assert_eq!(result["backend_id"], model.backend);
                let asset = core
                    .store()
                    .get_asset(result["asset_id"].as_str().unwrap())
                    .unwrap()
                    .unwrap();
                core.store().finish_job(&job.id, Ok(result)).unwrap();
                let saved = core.store().get_job(&job.id).unwrap().unwrap();
                assert_eq!(saved.state, JobState::Succeeded);
                assert_eq!(saved.parameters["cloud_task_id"], TASK_ID);
                assert_eq!(asset.metadata["origin"], "generated");
                assert_eq!(asset.metadata["cloud_task_id"], TASK_ID);
                assert_eq!(asset.metadata["model"], model.version);
                assert_eq!(asset.source_asset_id.as_deref(), input.asset_id());
                let format = output_format(&options.tuning);
                assert_eq!(asset.metadata["output_format"], json!(format));
                if model.provider == Provider::Tripo
                    && requires_tripo_conversion(format, &options.tuning)
                {
                    assert_eq!(saved.parameters["cloud_conversion_task_id"], CONVERT_ID);
                } else {
                    assert!(saved.parameters["cloud_conversion_task_id"].is_null());
                }
                let export = asset
                    .artifacts
                    .iter()
                    .find(|artifact| artifact.kind == "cloud_export");
                if native_tripo_fbx(format, &options.tuning) {
                    assert!(export.is_none());
                    assert!(asset.name.ends_with(".fbx"));
                    assert_eq!(
                        core.store()
                            .read_artifact(&asset.artifacts[0].id)
                            .unwrap()
                            .bytes,
                        FBX
                    );
                } else if let Some(export) = export {
                    assert_eq!(asset.mime_type, "model/gltf-binary");
                    let bytes = core.store().read_artifact(&export.id).unwrap().bytes;
                    if format == OutputFormat::Obj {
                        assert_eq!(export.mime_type, "application/zip");
                        let mut archive = zip::ZipArchive::new(Cursor::new(bytes)).unwrap();
                        assert_eq!(archive.len(), 3);
                        for (name, expected) in [
                            ("signed.obj", OBJ),
                            ("signed.mtl", MTL),
                            ("texture_0.png", &minimal_png()[..]),
                        ] {
                            let mut file = archive.by_name(name).unwrap();
                            let mut bytes = Vec::new();
                            file.read_to_end(&mut bytes).unwrap();
                            assert_eq!(bytes, expected);
                        }
                    } else {
                        assert_eq!(export.mime_type, "application/vnd.autodesk.fbx");
                        assert_eq!(bytes, FBX);
                    }
                } else {
                    assert_eq!(format, OutputFormat::Glb);
                }
                assert!(!serde_json::to_string(&saved).unwrap().contains(KEY));
                assert!(!serde_json::to_string(&saved).unwrap().contains(PROMPT));
                assert_eq!(mock.submissions.load(Ordering::Relaxed), 1);
                let rate_limited =
                    mock.image && matches!(model.backend.as_str(), "tripo-h31" | "meshy-75");
                assert_eq!(
                    mock.polls.load(Ordering::Relaxed),
                    if rate_limited { 2 } else { 1 }
                );
                server.abort();
            }
        }
    }

    #[tokio::test]
    async fn stalled_hosted_task_allows_cleanup_and_explicit_recovery_after_stop() {
        let root = tempfile::tempdir().unwrap();
        let model = Model::for_backend("tripo-h35").unwrap();
        model.provider.save_key(root.path(), KEY).unwrap();
        let core = OperationCore::open(root.path()).unwrap();
        let store = core.store();
        let scheduler = Arc::new(JobScheduler::owned("test".into()));
        let source = core
            .import_asset("local.glb", &minimal_triangle_glb())
            .unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let mock = MockProvider {
            model,
            options: Options::from([("output_format".into(), json!("fbx"))]),
            origin: format!("http://{}", listener.local_addr().unwrap()),
            image: false,
            submissions: Arc::new(AtomicUsize::new(0)),
            polls: Arc::new(AtomicUsize::new(0)),
        };
        let waiting = Arc::new(tokio::sync::Notify::new());
        let pending = waiting.clone();
        let conversions = Arc::new(AtomicUsize::new(0));
        let attempts = conversions.clone();
        let app = Router::new()
            .route(
                "/v3/tasks/provider-task-123",
                axum::routing::get(move |State(mock): State<MockProvider>, request: Request| {
                    let pending = pending.clone();
                    async move {
                        if mock.polls.fetch_add(1, Ordering::Relaxed) == 0 {
                            pending.notify_one();
                            return std::future::pending().await;
                        }
                        mock_provider(State(mock), request).await
                    }
                }),
            )
            .route(
                "/v3/models/convert",
                axum::routing::post(move || {
                    attempts.fetch_add(1, Ordering::Relaxed);
                    async { StatusCode::BAD_REQUEST }
                }),
            )
            .fallback(mock_provider)
            .with_state(mock.clone());
        let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let client = || {
            let mut client = CloudClient::new(model.provider, api_key(KEY).unwrap()).unwrap();
            client.base = format!("{}/v3", mock.origin);
            client.mock_origin = Some(mock.origin.clone());
            client
        };
        let parameters = json!({"backend_id":model.backend,"provider":model.provider,"input_mode":"text","tuning":mock.options});
        let (job, slot) = scheduler
            .submit(store, MODEL_GENERATION_OPERATION, None, &parameters)
            .unwrap();
        let hosted = slot.unwrap();
        let input = GenerationInput::Text {
            prompt: PROMPT.into(),
        };
        let run = client().run(&core, &job.id, model, &input, &mock.options);
        let local = async {
            waiting.notified().await;
            let local_job = crate::job_api::start_mesh_operation_job(
                core.clone(),
                scheduler.clone(),
                &source.id,
                meshharbor_core::MeshOperation::Cleanup,
                json!({}),
            )
            .unwrap();
            assert_eq!(local_job.state, JobState::Running);
            loop {
                let local_job = store.get_job(&local_job.id).unwrap().unwrap();
                if local_job.state.is_terminal() {
                    assert_eq!(local_job.state, JobState::Succeeded);
                    break;
                }
                sleep(Duration::from_millis(10)).await;
            }
            store.cancel_job(&job.id).unwrap();
        };
        let (result, ()) =
            tokio::time::timeout(Duration::from_secs(10), async { tokio::join!(run, local) })
                .await
                .unwrap();
        assert!(matches!(result, Err(CoreError::Cancelled)));
        store.finish_job(&job.id, result).unwrap();
        drop(hosted);
        let saved = store.get_job(&job.id).unwrap().unwrap();
        assert_eq!(saved.state, JobState::Cancelled);
        assert_eq!(saved.parameters["cloud_task_id"], TASK_ID);
        assert!(store.cloud_asset("tripo", TASK_ID).unwrap().is_none());

        // The generation was submitted, the conversion was not. Recovery
        // retrieves the GLB but must not initiate that missing paid step.
        let recovery = collection::Recovery::from_job(&saved).unwrap();
        let retry = store
            .create_running_job(MODEL_GENERATION_OPERATION, None, &saved.parameters)
            .unwrap();
        let result = recovery.run(&client(), &core, &retry).await.unwrap();
        assert!(
            result["export_warning"]
                .as_str()
                .unwrap()
                .contains("No conversion ID")
        );
        assert_eq!(
            result["asset_id"],
            store.cloud_asset("tripo", TASK_ID).unwrap().unwrap().id
        );
        store.finish_job(&retry.id, Ok(result)).unwrap();
        assert_eq!(mock.submissions.load(Ordering::Relaxed), 1);
        assert_eq!(conversions.load(Ordering::Relaxed), 0);
        server.abort();
    }

    #[tokio::test]
    async fn recovering_a_partial_result_after_restart_never_repeats_a_paid_request() {
        for backend in ["tripo-h35", "meshy-75"] {
            let root = tempfile::tempdir().unwrap();
            let model = Model::for_backend(backend).unwrap();
            let provider = model.provider;
            let tripo = provider == Provider::Tripo;
            provider.save_key(root.path(), KEY).unwrap();
            let tuning: Options = serde_json::from_value(if tripo {
                json!({"output_format":"fbx","export_orientation":"-y"})
            } else {
                json!({"output_format":"fbx"})
            })
            .unwrap();
            let core = OperationCore::open(root.path()).unwrap();
            let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let origin = format!("http://{}", listener.local_addr().unwrap());
            let mock = MockProvider {
                model,
                options: tuning.clone(),
                origin: origin.clone(),
                image: false,
                submissions: Arc::new(AtomicUsize::new(0)),
                polls: Arc::new(AtomicUsize::new(0)),
            };
            let downloads = Arc::new(AtomicUsize::new(0));
            let count = downloads.clone();
            let app = Router::new()
                .route(
                    "/signed.fbx",
                    axum::routing::get(move || {
                        let attempt = count.fetch_add(1, Ordering::Relaxed);
                        async move {
                            if attempt == 0 {
                                StatusCode::SERVICE_UNAVAILABLE.into_response()
                            } else {
                                FBX.into_response()
                            }
                        }
                    }),
                )
                .fallback(mock_provider)
                .with_state(mock.clone());
            let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
            let mut client = CloudClient::new(provider, api_key(KEY).unwrap()).unwrap();
            client.base = format!("{origin}{}", if tripo { "/v3" } else { "/openapi/v2" });
            client.mock_origin = Some(origin.clone());
            let parameters = json!({"backend_id":backend,"provider":provider,"input_mode":"text","tuning":tuning});
            let job = core
                .store()
                .create_running_job(MODEL_GENERATION_OPERATION, None, &parameters)
                .unwrap();
            let result = client
                .run(
                    &core,
                    &job.id,
                    model,
                    &GenerationInput::Text {
                        prompt: PROMPT.into(),
                    },
                    &tuning,
                )
                .await
                .unwrap();
            assert!(
                result["export_warning"]
                    .as_str()
                    .unwrap()
                    .contains("GLB is saved")
            );
            let asset_id = result["asset_id"].as_str().unwrap().to_owned();
            assert_eq!(
                core.store()
                    .get_asset(&asset_id)
                    .unwrap()
                    .unwrap()
                    .artifacts
                    .len(),
                1
            );
            core.store().finish_job(&job.id, Ok(result)).unwrap();
            drop(core);
            let core = OperationCore::open(root.path()).unwrap();
            let saved = core.store().get_job(&job.id).unwrap().unwrap();
            // No POST route exists during recovery, including the Tripo conversion.
            server.abort();
            let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let origin = format!("http://{}", listener.local_addr().unwrap());
            let mut mock = mock;
            mock.origin = origin.clone();
            let app = Router::new()
                .fallback(axum::routing::get(mock_provider))
                .with_state(mock.clone());
            let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
            let mut client = CloudClient::new(provider, api_key(KEY).unwrap()).unwrap();
            client.base = format!("{origin}{}", if tripo { "/v3" } else { "/openapi/v2" });
            client.mock_origin = Some(origin);
            for _ in 0..2 {
                let recovery = collection::Recovery::from_job(&saved).unwrap();
                let retry = core
                    .store()
                    .create_running_job(MODEL_GENERATION_OPERATION, None, &saved.parameters)
                    .unwrap();
                let result = recovery.run(&client, &core, &retry).await.unwrap();
                assert_eq!(result["asset_id"], asset_id);
                assert!(result.get("export_warning").is_none());
                core.store().finish_job(&retry.id, Ok(result)).unwrap();
            }
            assert_eq!(mock.submissions.load(Ordering::Relaxed), 1);
            let assets = core
                .store()
                .list_models_page(10, None, None, None)
                .unwrap()
                .items;
            assert_eq!(assets.len(), 1);
            assert_eq!(assets[0].artifacts.len(), 2);
            assert_eq!(
                assets[0].metadata["cloud_conversion_task_id"],
                saved.parameters["cloud_conversion_task_id"]
            );
            let store = core.store();
            let retry_download = async || {
                let retry = store
                    .create_running_job(MODEL_GENERATION_OPERATION, None, &saved.parameters)
                    .unwrap();
                let result = collection::Recovery::from_job(&saved)
                    .unwrap()
                    .run(&client, &core, &retry)
                    .await;
                match &result {
                    Ok(value) => store.finish_job(&retry.id, Ok(value.clone())).unwrap(),
                    Err(_) => store
                        .finish_job(&retry.id, Err(CoreError::Conflict("damaged".into())))
                        .unwrap(),
                };
                result
            };
            for file in &assets[0].artifacts {
                fs::remove_file(store.artifact_path(&file.id).unwrap()).unwrap();
            }
            let restored = retry_download().await.unwrap();
            assert_eq!(restored["asset_id"], asset_id);
            assert!(restored.get("export_warning").is_none());
            for file in &assets[0].artifacts {
                let path = store.artifact_path(&file.id).unwrap();
                let original = store.read_artifact(&file.id).unwrap().bytes;
                let mut damaged = original.clone();
                damaged[0] ^= 1;
                fs::write(&path, &damaged).unwrap();
                let result = retry_download().await;
                if file.kind == "cloud_export" {
                    assert!(
                        result.unwrap()["export_warning"]
                            .as_str()
                            .unwrap()
                            .contains("SHA-256")
                    );
                } else {
                    assert!(matches!(result, Err(CoreError::Conflict(_))));
                }
                assert_eq!(fs::read(&path).unwrap(), damaged);
                fs::write(path, original).unwrap();
            }
            assert_eq!(mock.submissions.load(Ordering::Relaxed), 1);
            server.abort();
        }
    }

    #[tokio::test]
    async fn connected_models_and_keys_follow_the_loopback_boundary() {
        let root = tempfile::tempdir().unwrap();
        let core = OperationCore::open(root.path()).unwrap();
        Provider::Meshy.save_key(root.path(), KEY).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::metadata(Provider::Meshy.key_path(root.path()))
                .unwrap()
                .permissions()
                .mode();
            assert_eq!(mode & 0o077, 0);
        }
        let app = crate::server::api_router(
            AppState {
                core: core.clone(),
                scheduler: Arc::new(JobScheduler::default()),
            },
            "engine-token".into(),
        );
        let request = |path: &str| {
            Request::builder()
                .uri(path)
                .header(header::HOST, "127.0.0.1:7432")
        };
        let runtime = app
            .clone()
            .oneshot(
                request("/api/v1/runtime")
                    .header(header::AUTHORIZATION, "Bearer engine-token")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        let body = to_bytes(runtime.into_body(), 1_000_000).await.unwrap();
        assert!(!String::from_utf8_lossy(&body).contains(KEY));
        let runtime: Value = serde_json::from_slice(&body).unwrap();
        let models = runtime["cloud_models"].as_array().unwrap();
        assert_eq!(
            models.len(),
            MODELS
                .iter()
                .filter(|model| model.available_at(SystemTime::now()))
                .count()
        );
        for model in models {
            assert_eq!(model["connected"], model["provider"] == "meshy");
        }
        assert!(
            runtime["operations"]
                .as_array()
                .unwrap()
                .contains(&json!(MODEL_GENERATION_OPERATION))
        );
        let incompatible = app.clone().oneshot(request("/api/v1/generation")
            .method("POST")
            .header(header::AUTHORIZATION, "Bearer engine-token")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(json!({
                "input": {"kind":"text","prompt":"A cup"},
                "parameters": {"backend_id":"meshy-t25","tuning":{"geometry_resolution":"4k"}}
            }).to_string())).unwrap()).await.unwrap();
        assert_eq!(incompatible.status(), StatusCode::BAD_REQUEST);
        assert!(core.store().list_jobs(10).unwrap().is_empty());
        let settings = "/api/v1/connections/cloud/meshy";
        let denied = app
            .clone()
            .oneshot(
                request(settings)
                    .method("DELETE")
                    .header(header::AUTHORIZATION, "Bearer engine-token")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(denied.status(), StatusCode::UNAUTHORIZED);
        let disconnected = app
            .oneshot(
                request(settings)
                    .method("DELETE")
                    .header(header::ORIGIN, "http://127.0.0.1:7432")
                    .header("x-meshharbor-dashboard", "local-ui-v1")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(disconnected.status(), StatusCode::OK);
        assert!(!Provider::Meshy.connected(root.path()));
    }

    #[test]
    fn legacy_meshy_7_is_image_only_and_leaves_the_catalog_at_retirement() {
        let legacy = Model::for_backend("meshy-7").unwrap();
        let retirement = SystemTime::UNIX_EPOCH + Duration::from_secs(1_798_675_200);
        assert!(legacy.available_at(retirement - Duration::from_secs(1)));
        assert!(!legacy.available_at(retirement));
        assert_eq!(legacy.input_modes, &[GenerationInputMode::Image]);
        assert!(
            Model::for_backend("meshy-75")
                .unwrap()
                .available_at(retirement)
        );
        assert!(legacy.fields(GenerationInputMode::Text).is_empty());
    }

    #[test]
    fn download_hosts_are_scoped_to_the_selected_provider() {
        let tripo = CloudClient::new(Provider::Tripo, api_key(KEY).unwrap()).unwrap();
        let meshy = CloudClient::new(Provider::Meshy, api_key(KEY).unwrap()).unwrap();
        assert!(
            tripo
                .download_url(&json!(
                    "https://openapi.cdn.tripo3d.com/model.glb?signature=test"
                ))
                .is_ok()
        );
        assert!(
            meshy
                .download_url(&json!("https://assets.meshy.ai/model.glb?signature=test"))
                .is_ok()
        );
        for url in [
            "https://127.0.0.1/model.glb",
            "https://assets.meshy.ai.example.com/model.glb",
            "https://key@assets.meshy.ai/model.glb",
            "http://assets.meshy.ai/model.glb",
            "https://openapi.cdn.tripo3d.com/model.glb",
        ] {
            assert!(meshy.download_url(&json!(url)).is_err(), "{url}");
        }
    }
}
