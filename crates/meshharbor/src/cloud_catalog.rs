//! Model identities and request constraints loaded from the provider catalogs.

use std::{
    collections::BTreeMap,
    sync::LazyLock,
    time::{Duration, SystemTime},
};

use meshharbor_core::{CoreError, CoreResult, GenerationInputMode};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::cloud_generation::Provider;

pub(crate) type Options = BTreeMap<String, Value>;
type Conditions = BTreeMap<String, Vec<Value>>;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CatalogFile {
    provider: Provider,
    prompt_max_chars: usize,
    #[serde(rename = "sources")]
    _sources: Vec<String>,
    models: Vec<ModelEntry>,
    options: Vec<CatalogParameter>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ModelEntry {
    backend: String,
    version: String,
    title: String,
    input_modes: Vec<GenerationInputMode>,
    output_formats: Vec<OutputFormat>,
    #[serde(default)]
    retire_at_unix: Option<u64>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub(crate) enum OutputFormat {
    Glb,
    Gltf,
    Fbx,
    Obj,
    Stl,
    Usdz,
    #[serde(rename = "3mf")]
    ThreeMf,
}

impl OutputFormat {
    pub(crate) fn extension(self) -> &'static str {
        match self {
            Self::Glb => "glb",
            Self::Gltf => "gltf",
            Self::Fbx => "fbx",
            Self::Obj => "obj",
            Self::Stl => "stl",
            Self::Usdz => "usdz",
            Self::ThreeMf => "3mf",
        }
    }

    pub(crate) fn from_options(options: &Options) -> Self {
        options
            .get("output_format")
            .and_then(|value| serde_json::from_value(value.clone()).ok())
            .unwrap_or(Self::Glb)
    }
}

#[derive(Deserialize)]
struct CatalogParameter {
    #[serde(flatten)]
    field: Parameter,
    #[serde(default)]
    models: Vec<String>,
    #[serde(default)]
    input_modes: Vec<GenerationInputMode>,
    #[serde(default)]
    model_overrides: BTreeMap<String, ModelOverride>,
}

#[derive(Clone, Copy, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
enum Kind {
    Boolean,
    Choice,
    Integer,
    Text,
}

#[derive(Clone, Deserialize, Serialize, JsonSchema)]
pub(crate) struct Parameter {
    id: String,
    label: String,
    section: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    description: Option<String>,
    kind: Kind,
    #[serde(default)]
    default: Value,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    values: Vec<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    min: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    max: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    max_chars: Option<usize>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    requires: Conditions,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    variants: Vec<Variant>,
}

#[derive(Clone, Deserialize, Serialize, JsonSchema)]
struct Variant {
    when: Conditions,
    #[serde(flatten)]
    changes: Override,
}

#[derive(Clone, Deserialize, Serialize, JsonSchema)]
struct Override {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    default: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    min: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    max: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    values: Option<Vec<Value>>,
}

#[derive(Deserialize)]
struct ModelOverride {
    #[serde(flatten)]
    changes: Override,
    #[serde(default)]
    variants: Vec<Variant>,
}

impl Parameter {
    fn apply(&mut self, changes: &Override) {
        if let Some(default) = &changes.default {
            self.default = default.clone();
        }
        self.min = changes.min.or(self.min);
        self.max = changes.max.or(self.max);
        if let Some(values) = &changes.values {
            self.values.clone_from(values);
        }
    }

    fn valid(&self, value: &Value) -> bool {
        match self.kind {
            Kind::Boolean => value.is_boolean(),
            Kind::Choice => self.values.contains(value),
            Kind::Integer => value.as_i64().is_some_and(|number| {
                const MAX_SAFE_INTEGER: i64 = 9_007_199_254_740_991;
                number >= self.min.unwrap_or(-MAX_SAFE_INTEGER)
                    && number <= self.max.unwrap_or(MAX_SAFE_INTEGER)
            }),
            Kind::Text => value.as_str().is_some_and(|text| {
                !text.trim().is_empty()
                    && !text.contains('\0')
                    && self
                        .max_chars
                        .is_some_and(|max| text.chars().count() <= max)
            }),
        }
    }
}

fn matches(conditions: &Conditions, effective: &Options) -> bool {
    conditions
        .iter()
        .all(|(id, values)| values.contains(effective.get(id).unwrap_or(&Value::Null)))
}

pub(crate) struct Model {
    pub(crate) provider: Provider,
    pub(crate) backend: String,
    pub(crate) version: String,
    pub(crate) title: String,
    pub(crate) input_modes: Vec<GenerationInputMode>,
    pub(crate) output_formats: Vec<OutputFormat>,
    pub(crate) prompt_max_chars: usize,
    retire_at_unix: Option<u64>,
    image: Vec<Parameter>,
    text: Vec<Parameter>,
}

pub(crate) static MODELS: LazyLock<Vec<Model>> = LazyLock::new(|| {
    [
        include_str!("../../../registry/models/tripo.json"),
        include_str!("../../../registry/models/meshy.json"),
    ]
    .into_iter()
    .flat_map(load_catalog)
    .collect()
});

fn load_catalog(source: &str) -> Vec<Model> {
    let catalog: CatalogFile = serde_json::from_str(source).expect("bundled cloud model catalog");
    catalog
        .models
        .into_iter()
        .map(|entry| {
            let format = Parameter {
                id: "output_format".into(),
                label: "Output format".into(),
                section: "Output".into(),
                description: Some(match catalog.provider {
                    Provider::Tripo => "Non-GLB exports may use a separate Tripo conversion task and credits. Native quad FBX does not need conversion.",
                    Provider::Meshy => "The selected file is saved alongside a GLB for preview and mesh tools.",
                }.into()),
                kind: Kind::Choice,
                default: Value::from("glb"),
                values: entry.output_formats.iter().map(|format| Value::from(format.extension())).collect(),
                min: None,
                max: None,
                max_chars: None,
                requires: Conditions::new(),
                variants: Vec::new(),
            };
            let fields = |mode| {
                if !entry.input_modes.contains(&mode) {
                    return Vec::new();
                }
                std::iter::once(format.clone()).chain(catalog
                    .options
                    .iter()
                    .filter(|option| {
                        (option.models.is_empty() || option.models.contains(&entry.backend))
                            && (option.input_modes.is_empty() || option.input_modes.contains(&mode))
                    })
                    .map(|option| {
                        let mut field = option.field.clone();
                        if let Some(changes) = option.model_overrides.get(&entry.backend) {
                            field.apply(&changes.changes);
                            field.variants.extend(changes.variants.clone());
                        }
                        field
                    }))
                    .collect()
            };
            let image = fields(GenerationInputMode::Image);
            let text = fields(GenerationInputMode::Text);
            Model {
                provider: catalog.provider,
                backend: entry.backend,
                version: entry.version,
                title: entry.title,
                input_modes: entry.input_modes,
                output_formats: entry.output_formats,
                prompt_max_chars: catalog.prompt_max_chars,
                retire_at_unix: entry.retire_at_unix,
                image,
                text,
            }
        })
        .collect()
}

impl Model {
    pub(crate) fn for_backend(id: &str) -> Option<&'static Self> {
        MODELS.iter().find(|model| model.backend == id)
    }

    pub(crate) fn available_at(&self, now: SystemTime) -> bool {
        self.retire_at_unix
            .is_none_or(|retirement| now < SystemTime::UNIX_EPOCH + Duration::from_secs(retirement))
    }

    pub(crate) fn check_availability(&self) -> CoreResult<()> {
        if !self.available_at(SystemTime::now()) {
            return Err(CoreError::OperationUnavailable(format!(
                "{} has been retired for 3D generation. Select another model.",
                self.title
            )));
        }
        Ok(())
    }

    pub(crate) fn fields(&self, input: GenerationInputMode) -> &[Parameter] {
        match input {
            GenerationInputMode::Image => &self.image,
            GenerationInputMode::Text => &self.text,
        }
    }

    pub(crate) fn validate_options(
        &self,
        mode: GenerationInputMode,
        values: &Options,
    ) -> CoreResult<()> {
        let fields = self.fields(mode);
        if let Some(unknown) = values
            .keys()
            .find(|id| !fields.iter().any(|field| &field.id == *id))
        {
            return Err(CoreError::InvalidInput(format!(
                "Option '{unknown}' is not supported for {} with this input.",
                self.title
            )));
        }
        // Catalog fields are in dependency order. A hidden field has no effective value.
        let mut effective = Options::new();
        for field in fields {
            let requested = values.get(&field.id);
            if !matches(&field.requires, &effective) {
                if requested.is_some() {
                    return Err(CoreError::InvalidInput(format!(
                        "{} is unavailable with the selected settings for {}.",
                        field.id, self.title
                    )));
                }
                continue;
            }
            let mut resolved = field.clone();
            for variant in &field.variants {
                if matches(&variant.when, &effective) {
                    resolved.apply(&variant.changes);
                }
            }
            if let Some(requested) = requested {
                if !resolved.valid(requested) {
                    return Err(CoreError::InvalidInput(format!(
                        "{} has an unsupported value for {} and the selected settings.",
                        field.id, self.title
                    )));
                }
                effective.insert(field.id.clone(), requested.clone());
            } else {
                effective.insert(field.id.clone(), resolved.default);
            }
        }
        Ok(())
    }

    pub(crate) fn recorded_options(&self, mode: GenerationInputMode, values: &Options) -> Options {
        self.fields(mode)
            .iter()
            .filter(|field| !matches!(field.kind, Kind::Text))
            .filter_map(|field| {
                values
                    .get(&field.id)
                    .map(|value| (field.id.clone(), value.clone()))
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use GenerationInputMode::{Image, Text};
    use serde_json::json;

    #[test]
    fn bundled_catalog_fields_are_unique_and_ordered_before_their_dependents() {
        let mut backend_ids = std::collections::BTreeSet::new();
        for model in MODELS.iter() {
            assert!(backend_ids.insert(&model.backend), "{}", model.backend);
            assert_eq!(model.output_formats.first(), Some(&OutputFormat::Glb));
            for &input in &model.input_modes {
                for format in &model.output_formats {
                    let output = Options::from([("output_format".into(), json!(format))]);
                    assert!(model.validate_options(input, &output).is_ok());
                }
                let mut seen = std::collections::BTreeSet::new();
                for parameter in model.fields(input) {
                    for (parent, values) in parameter.requires.iter().chain(
                        parameter
                            .variants
                            .iter()
                            .flat_map(|variant| variant.when.iter()),
                    ) {
                        // An absent controller is permitted only when the catalog explicitly allows it.
                        assert!(
                            seen.contains(parent) || values.contains(&Value::Null),
                            "{}: {} must precede {}",
                            model.backend,
                            parent,
                            parameter.id
                        );
                    }
                    assert!(
                        seen.insert(parameter.id.clone()),
                        "{}: {}",
                        model.backend,
                        parameter.id
                    );
                    assert!(
                        parameter.default.is_null() || parameter.valid(&parameter.default),
                        "{}: invalid default for {}",
                        model.backend,
                        parameter.id
                    );
                    assert!(!matches!(
                        parameter.id.as_str(),
                        "model"
                            | "ai_model"
                            | "input"
                            | "prompt"
                            | "image_url"
                            | "target_formats"
                            | "mode"
                    ));
                }
                assert!(model.validate_options(input, &Options::new()).is_ok());
            }
        }
    }

    #[test]
    fn validates_model_input_and_option_dependencies() {
        let cases = [
            (
                "tripo-h35",
                Text,
                json!({"upscale":true,"geometry_quality":"detailed","face_limit":4000000}),
                true,
            ),
            ("tripo-h35", Text, json!({"face_limit":4000000}), false),
            ("tripo-h35", Image, json!({"smart_low_poly":true}), false),
            (
                "tripo-h31",
                Image,
                json!({"smart_low_poly":true,"face_limit":20001}),
                false,
            ),
            ("tripo-p2", Image, json!({"quad":true}), false),
            (
                "tripo-p2",
                Image,
                json!({"output_format":"fbx","quad":true,"face_limit":25000}),
                true,
            ),
            (
                "tripo-p2",
                Image,
                json!({"output_format":"fbx","quad":true,"face_limit":25001}),
                false,
            ),
            (
                "tripo-h35",
                Text,
                json!({"output_format":"fbx","quad":true}),
                false,
            ),
            ("meshy-75", Text, json!({"output_format":"gltf"}), false),
            ("tripo-p1", Text, json!({"face_limit":20001}), false),
            (
                "tripo-p1",
                Image,
                json!({"negative_prompt":"No handle"}),
                false,
            ),
            (
                "tripo-h31",
                Text,
                json!({"texture":false,"pbr":true}),
                false,
            ),
            (
                "tripo-h31",
                Text,
                json!({"texture":false,"generate_parts":true}),
                true,
            ),
            (
                "meshy-75",
                Image,
                json!({"geometry_resolution":"4k","texture_resolution":"8k"}),
                true,
            ),
            ("meshy-6", Image, json!({"geometry_resolution":"4k"}), false),
            ("meshy-6", Text, json!({"texture_model":"meshy-n1"}), false),
            (
                "meshy-6",
                Image,
                json!({"texture_model":"meshy-n1","texture_resolution":"2k"}),
                true,
            ),
            (
                "meshy-75",
                Text,
                json!({"texture_model":"meshy-n1","enable_pbr":true}),
                false,
            ),
            (
                "meshy-75",
                Text,
                json!({"texture_model":"meshy-n1","texture_resolution":"8k"}),
                false,
            ),
            (
                "meshy-75",
                Text,
                json!({"should_remesh":true,"decimation_mode":1,"target_polycount":30000}),
                false,
            ),
            (
                "meshy-6-lite",
                Image,
                json!({"target_polycount":1234}),
                true,
            ),
            ("meshy-t2", Text, json!({"target_polycount":15001}), false),
            (
                "meshy-t25",
                Image,
                json!({"auto_polycount":true,"target_polycount":15001}),
                false,
            ),
            ("meshy-t25", Text, json!({"target_polycount":15001}), true),
            ("meshy-t25", Text, json!({"auto_polycount":true}), false),
            ("meshy-75", Text, json!({"origin_at":"center"}), false),
            (
                "meshy-75",
                Text,
                json!({"auto_size":true,"origin_at":"center"}),
                true,
            ),
        ];
        for (backend, mode, raw, expected) in cases {
            let model = Model::for_backend(backend).unwrap();
            let options = serde_json::from_value(raw).unwrap();
            assert_eq!(
                model.validate_options(mode, &options).is_ok(),
                expected,
                "{backend}: {options:?}"
            );
        }
    }

    #[test]
    fn records_cloud_settings_without_persisting_free_text() {
        let model = Model::for_backend("tripo-h31").unwrap();
        let options =
            serde_json::from_value(json!({"negative_prompt":"private text", "model_seed":31}))
                .unwrap();
        assert!(model.validate_options(Text, &options).is_ok());
        assert_eq!(
            json!(model.recorded_options(Text, &options)),
            json!({"model_seed":31})
        );
    }
}
