use meshharbor_core::{Accelerator, GenerationInput, GenerationOptions, OptionalPackage};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

#[derive(Debug, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub(crate) struct GenerateModel {
    pub input: GenerationInput,
    #[serde(default)]
    pub parameters: GenerationOptions,
}

/// How many models one request can ask for.
pub(crate) const VARIANTS: std::ops::RangeInclusive<u64> = 2..=8;

#[derive(Debug, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub(crate) struct GenerateVariants {
    pub input: GenerationInput,
    /// `seed` is that of the first model. The others follow in steps of 100.
    #[serde(default)]
    pub parameters: GenerationOptions,
    #[schemars(range(min = 2, max = 8))]
    pub count: u64,
}

#[derive(Debug, Deserialize, Serialize, JsonSchema, clap::Args)]
#[serde(deny_unknown_fields)]
pub(crate) struct SimplifyMesh {
    #[arg(long)]
    pub target_triangles: u64,
    #[arg(long, default_value_t = crate::cli::default_max_error())]
    #[serde(default = "crate::cli::default_max_error")]
    pub max_error: f32,
}

#[derive(Debug, Default, Deserialize, Serialize, JsonSchema, clap::Args)]
#[serde(default, deny_unknown_fields)]
pub(crate) struct CleanupMesh {
    #[arg(long)]
    pub for_retopology: bool,
}

#[derive(Debug, Default, Deserialize, Serialize, JsonSchema, clap::Args)]
#[serde(default, deny_unknown_fields)]
pub(crate) struct VoxelRemesh {
    #[arg(long)]
    #[serde(skip_serializing_if = "Option::is_none")]
    pub resolution: Option<u32>,
}

#[derive(Debug, Default, Deserialize, Serialize, JsonSchema, clap::Args)]
#[serde(default, deny_unknown_fields)]
pub(crate) struct UnwrapUv {
    #[arg(long)]
    #[serde(skip_serializing_if = "Option::is_none")]
    pub resolution: Option<u32>,
    #[arg(long)]
    #[serde(skip_serializing_if = "Option::is_none")]
    pub padding: Option<u32>,
}

#[derive(Debug, Default, Deserialize, Serialize, JsonSchema, clap::Args)]
#[serde(default, deny_unknown_fields)]
pub(crate) struct OptimizeRendering {
    #[arg(long)]
    #[serde(skip_serializing_if = "Option::is_none")]
    pub overdraw_threshold: Option<f32>,
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize, JsonSchema, clap::ValueEnum)]
#[serde(rename_all = "snake_case")]
pub(crate) enum TextureFormat {
    /// Keep PNG as PNG and JPEG as JPEG.
    Original,
    /// Smaller files that browsers and Blender read.
    Webp,
    /// GPU-compressed textures that need KHR_texture_basisu support.
    Ktx2,
}

#[derive(Debug, Default, Deserialize, Serialize, JsonSchema, clap::Args)]
#[serde(default, deny_unknown_fields)]
pub(crate) struct OptimizeTextures {
    /// Longest side in pixels (16 to 8192, default 2048). Smaller textures keep their size.
    #[arg(long)]
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_size: Option<u32>,
    /// Output format (default webp).
    #[arg(long, value_enum)]
    #[serde(skip_serializing_if = "Option::is_none")]
    pub format: Option<TextureFormat>,
    /// Encoder quality from 1 to 100 (default 85).
    #[arg(long)]
    #[serde(skip_serializing_if = "Option::is_none")]
    pub quality: Option<u8>,
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize, JsonSchema, clap::ValueEnum)]
#[serde(rename_all = "snake_case")]
pub(crate) enum PreparePreset {
    /// One compressed GLB with WebP textures and up to 100,000 triangles.
    Web,
    /// An uncompressed GLB with up to 50,000 triangles and three levels of detail.
    Game,
}

#[derive(Debug, Deserialize, Serialize, JsonSchema, clap::Args)]
#[serde(deny_unknown_fields)]
pub(crate) struct PrepareMesh {
    #[arg(long, value_enum)]
    pub preset: PreparePreset,
    /// Hard triangle limit. The preset's own limit gives way to the error tolerance instead.
    #[arg(long)]
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_triangles: Option<u64>,
    #[arg(long)]
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_error: Option<f32>,
    /// Longest texture side in pixels (16 to 8192, default 2048).
    #[arg(long)]
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub texture_size: Option<u32>,
    #[arg(long, value_enum)]
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub texture_format: Option<TextureFormat>,
    /// Levels of detail to save besides the model (0 to 4), each with half the triangles.
    #[arg(long)]
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lods: Option<u32>,
}

#[derive(Debug, Default, Deserialize, Serialize, JsonSchema, clap::Args)]
#[serde(default, deny_unknown_fields)]
pub(crate) struct RetopologizeLato2 {
    #[arg(long)]
    #[serde(skip_serializing_if = "Option::is_none")]
    pub backend_id: Option<String>,
    #[arg(long)]
    #[serde(skip_serializing_if = "Option::is_none")]
    pub target_triangles: Option<usize>,
    #[arg(long)]
    #[serde(skip_serializing_if = "Option::is_none")]
    pub atlas_resolution: Option<u32>,
    /// LATO.2 sampling seed. Defaults to 42; change it to try a different mesh.
    #[arg(long)]
    #[serde(skip_serializing_if = "Option::is_none")]
    pub seed: Option<u32>,
}

#[derive(Debug, Deserialize, Serialize, JsonSchema, clap::Args)]
#[serde(deny_unknown_fields)]
pub(crate) struct RepartMesh {
    /// The rendered view (0 to 11) that the clicks refer to.
    #[arg(long)]
    pub view: u32,
    /// A pixel X,Y on the part, from the upper-left corner of the 1024 pixel view.
    #[arg(long, required = true, value_name = "X,Y", value_parser = parse_click)]
    pub include: Vec<Click>,
    /// A pixel X,Y that is not on the part. A selection has up to 16 clicks in all.
    #[arg(long, value_name = "X,Y", value_parser = parse_click)]
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub exclude: Vec<Click>,
    /// auto, geosam2-mlx, or geosam2-cuda.
    #[arg(long)]
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub backend_id: Option<String>,
}

pub(crate) type Click = [f32; 2];

#[derive(Debug, Deserialize, Serialize, JsonSchema, clap::Args)]
#[serde(deny_unknown_fields)]
pub(crate) struct CompareMeshes {
    /// The model or version to measure against. Relative distances are shares of its size.
    #[arg(long)]
    pub reference_asset_id: String,
    /// Points sampled on each surface (1,000 to 1,000,000). Defaults to 100,000.
    #[arg(long)]
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub samples: Option<u32>,
}

fn parse_click(value: &str) -> Result<Click, String> {
    value
        .split_once(',')
        .and_then(|(x, y)| Some([x.trim().parse().ok()?, y.trim().parse().ok()?]))
        .ok_or_else(|| "write a click as X,Y, for example 512,400".into())
}

#[derive(Debug, Default, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub(crate) struct CompressMesh {}

#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, JsonSchema, clap::ValueEnum)]
#[serde(rename_all = "snake_case")]
pub(crate) enum RuntimePackage {
    /// The environment and every model file that the backend needs.
    #[default]
    Base,
    /// Weights for several posed views.
    Multiview,
    /// The model that estimates the camera of an image.
    Camera,
}

impl RuntimePackage {
    pub(crate) fn optional(self) -> Option<OptionalPackage> {
        match self {
            Self::Base => None,
            Self::Multiview => Some(OptionalPackage::Multiview),
            Self::Camera => Some(OptionalPackage::Camera),
        }
    }
}

#[derive(Debug, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub(crate) struct InstallBackend {
    pub confirmed: bool,
    #[serde(default)]
    pub confirm_gated_access: bool,
    #[serde(default)]
    pub package: RuntimePackage,
}

#[derive(Debug, Default, Deserialize, Serialize, JsonSchema)]
#[serde(default, deny_unknown_fields)]
pub(crate) struct RetryJob {
    #[serde(default)]
    pub confirm_download: bool,
}

#[derive(Clone, Copy, Debug, Deserialize, JsonSchema, clap::ValueEnum)]
#[serde(rename_all = "snake_case")]
pub(crate) enum AccountScope {
    Mlx,
    Cuda,
}

impl AccountScope {
    pub(crate) fn segment(self) -> &'static str {
        match self {
            Self::Mlx => "mlx",
            Self::Cuda => "cuda",
        }
    }
}

impl From<AccountScope> for Accelerator {
    fn from(scope: AccountScope) -> Self {
        match scope {
            AccountScope::Mlx => Self::Mlx,
            AccountScope::Cuda => Self::Cuda,
        }
    }
}
