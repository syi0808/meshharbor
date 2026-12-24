//! The model files of each backend: which ones, where they are kept, and how
//! they are downloaded.
//!
//! Every repository is pinned to a revision and every checkpoint to a SHA-256.
//! Files that are already in the shared Hugging Face cache are linked from there.
//! Locations are those of earlier versions, so downloaded files are kept.

use std::{
    env, fs,
    path::{Path, PathBuf},
};

use super::{Backend, Family, ManagedRuntime, OptionalPackage, status::ModelCache};
use crate::{
    CoreError, CoreResult,
    huggingface_access::{DINO_REPO, DINO_REVISION},
    huggingface_cache::{
        hub_snapshot, link_snapshot_files, present, shared_file, shared_hub_cache,
    },
    job_execution::JobExecution,
    model_environment::ModelEnvironment,
    model_storage::{
        Directory, EntryKind, File as RegularFile, LocalEntry, Weight, inspect, remove_entries,
        weight_matches_sha,
    },
};

pub(crate) struct File {
    pub path: &'static str,
    /// Known for the files that Hugging Face stores by their content.
    sha256: Option<&'static str>,
}

const fn pinned(path: &'static str, sha256: &'static str) -> File {
    File {
        path,
        sha256: Some(sha256),
    }
}

const fn text(path: &'static str) -> File {
    File { path, sha256: None }
}

#[derive(Clone, Copy, PartialEq)]
enum Place {
    /// The Hugging Face cache in the runtime's home directory.
    HubCache,
    /// A directory below the runtime's weights.
    Weights(&'static str),
}

pub(crate) struct Repo {
    id: &'static str,
    revision: &'static str,
    place: Place,
    files: &'static [File],
}

/// A file that is not published on Hugging Face.
struct Download {
    url: &'static str,
    /// Below the runtime's weights.
    path: &'static str,
    sha256: &'static str,
}

const PIXAL3D: &[File] = &[
    text("pipeline.json"),
    pinned(
        "ckpts/ss_flow_img_dit_1_3B_64_bf16.safetensors",
        "6d0147bb347eb61fa81c304cc68c7fd69d447e91870357a549b47e1d0fd77242",
    ),
    pinned(
        "ckpts/ss_dec_conv3d_16l8_fp16.safetensors",
        "1c76d4a40519aa2d711cc263a8404105231ac26db31d946bed48b84fee79009a",
    ),
    pinned(
        "ckpts/slat_flow_img2shape_dit_1_3B_512_bf16.safetensors",
        "63569838c1da93f010e2fa805b202ecf802cc758830230abac202a81b70e5b45",
    ),
    pinned(
        "ckpts/shape_dec_next_dc_f16c32_fp16.safetensors",
        "e3b718d3e43e4f8780e9a24ac6fff231811a67e3b058e336e10fe654c911d581",
    ),
    pinned(
        "ckpts/slat_flow_img2shape_dit_1_3B_1024_bf16.safetensors",
        "3e6d1df0e62bc5bc863320d1d63d6b996235eef4abb8b851e878c88f316369f1",
    ),
    pinned(
        "ckpts/slat_flow_imgshape2tex_dit_1_3B_1024_bf16.safetensors",
        "65df179ad02f9e92bc18335d7861fadd95f268e6249217352468dd83cb79d1d0",
    ),
    pinned(
        "ckpts/tex_dec_next_dc_f16c32_fp16.safetensors",
        "97ea69addea2ecd9312910f5f548234665eef51c088386180b7cd5b258645e3c",
    ),
];
const PIXAL3D_MULTIVIEW: &[File] = &[
    text("pipeline_mv.json"),
    pinned(
        "ckpts/ss_flow_img_dit_1_3B_64_bf16_mv.safetensors",
        "e7ce63050e317cff70ed2c6dfcc549e668cd948c47347f31985fd4996b4ce5a6",
    ),
    pinned(
        "ckpts/ss_dec_conv3d_16l8_fp16.safetensors",
        "1c76d4a40519aa2d711cc263a8404105231ac26db31d946bed48b84fee79009a",
    ),
    pinned(
        "ckpts/slat_flow_img2shape_dit_1_3B_512_bf16_mv.safetensors",
        "043a0d7fc7ee81792fcb22f836c91f5aaf69f4fda15e25c38488db13dd7b77ec",
    ),
    pinned(
        "ckpts/shape_dec_next_dc_f16c32_fp16.safetensors",
        "e3b718d3e43e4f8780e9a24ac6fff231811a67e3b058e336e10fe654c911d581",
    ),
    pinned(
        "ckpts/slat_flow_img2shape_dit_1_3B_1024_bf16_mv.safetensors",
        "37b75c8f0f089a7e3e825dec035ac83b9c989efd14d0c8ada6a620d2be561c71",
    ),
    pinned(
        "ckpts/slat_flow_imgshape2tex_dit_1_3B_1024_bf16_mv.safetensors",
        "887fed6155fea44afbdab7130858984765d04a5b809b0993db0d3f0195060d86",
    ),
    pinned(
        "ckpts/tex_dec_next_dc_f16c32_fp16.safetensors",
        "97ea69addea2ecd9312910f5f548234665eef51c088386180b7cd5b258645e3c",
    ),
];
// Without the 1024 flow models, because the engine only makes models at 512.
const TRELLIS2: &[File] = &[
    text("pipeline.json"),
    text("ckpts/ss_flow_img_dit_1_3B_64_bf16.json"),
    pinned(
        "ckpts/ss_flow_img_dit_1_3B_64_bf16.safetensors",
        "ca01377c485bec418076d38ee80166d32dc776d744f2553b835cba1e97a7abf6",
    ),
    text("ckpts/shape_dec_next_dc_f16c32_fp16.json"),
    pinned(
        "ckpts/shape_dec_next_dc_f16c32_fp16.safetensors",
        "e3b718d3e43e4f8780e9a24ac6fff231811a67e3b058e336e10fe654c911d581",
    ),
    text("ckpts/slat_flow_img2shape_dit_1_3B_512_bf16.json"),
    pinned(
        "ckpts/slat_flow_img2shape_dit_1_3B_512_bf16.safetensors",
        "ec5e0917ef9b7e25ad51dffc7d19687a42019871f94239f2fa7f86264c55b70f",
    ),
    text("ckpts/tex_dec_next_dc_f16c32_fp16.json"),
    pinned(
        "ckpts/tex_dec_next_dc_f16c32_fp16.safetensors",
        "97ea69addea2ecd9312910f5f548234665eef51c088386180b7cd5b258645e3c",
    ),
    text("ckpts/slat_flow_imgshape2tex_dit_1_3B_512_bf16.json"),
    pinned(
        "ckpts/slat_flow_imgshape2tex_dit_1_3B_512_bf16.safetensors",
        "8371aa1c5d13be79dcd5ddfd2cf3835e902e204dc34427169a1c702828e1a94d",
    ),
];
const TRELLIS_STRUCTURE_DECODER: &[File] = &[
    text("ckpts/ss_dec_conv3d_16l8_fp16.json"),
    pinned(
        "ckpts/ss_dec_conv3d_16l8_fp16.safetensors",
        "1c76d4a40519aa2d711cc263a8404105231ac26db31d946bed48b84fee79009a",
    ),
];
const TRELLIS_IMAGE_STRUCTURE: &[File] = &[
    text("ckpts/ss_flow_img_dit_L_16l8_fp16.json"),
    pinned(
        "ckpts/ss_flow_img_dit_L_16l8_fp16.safetensors",
        "96dc6bfd4136fd950af564dd16b4ae533c9ba6af8f26c670646b2a9f2789b1db",
    ),
    text("ckpts/ss_dec_conv3d_16l8_fp16.json"),
    pinned(
        "ckpts/ss_dec_conv3d_16l8_fp16.safetensors",
        "1c76d4a40519aa2d711cc263a8404105231ac26db31d946bed48b84fee79009a",
    ),
];
const TRELLIS_DECODERS: &[File] = &[
    text("ckpts/ss_dec_conv3d_16l8_fp16.json"),
    pinned(
        "ckpts/ss_dec_conv3d_16l8_fp16.safetensors",
        "1c76d4a40519aa2d711cc263a8404105231ac26db31d946bed48b84fee79009a",
    ),
    text("ckpts/slat_dec_mesh_swin8_B_64l8m256c_fp16.json"),
    pinned(
        "ckpts/slat_dec_mesh_swin8_B_64l8m256c_fp16.safetensors",
        "3e87aba94b5786407eb06d0502c1ed0885a0027a3f2b8537bfe15b0a92c01859",
    ),
];
const TRELLIS_TEXT: &[File] = &[
    text("pipeline.json"),
    text("ckpts/ss_flow_txt_dit_L_16l8_fp16.json"),
    pinned(
        "ckpts/ss_flow_txt_dit_L_16l8_fp16.safetensors",
        "fbe712778a6a62fb7df44467972939b3c33e503fd971076caa4cd673e1aa37a3",
    ),
    text("ckpts/slat_flow_txt_dit_L_64l8p2_fp16.json"),
    pinned(
        "ckpts/slat_flow_txt_dit_L_64l8p2_fp16.safetensors",
        "3e6609ba6ce2d9e6442a04c06043b0f927bdc5bc21d34795b72811d668a401e3",
    ),
];
const CLIP: &[File] = &[
    text("config.json"),
    pinned(
        "model.safetensors",
        "a2bf730a0c7debf160f7a6b50b3aaf3703e7e88ac73de7a314903141db026dcb",
    ),
    text("merges.txt"),
    text("special_tokens_map.json"),
    text("tokenizer.json"),
    text("tokenizer_config.json"),
    text("vocab.json"),
];
const LATO2: &[File] = &[
    pinned(
        "vflow.pt",
        "adc940082cdd771429e45a1f743e122b4476738bd0112c3eb45878867ad2ec72",
    ),
    pinned(
        "vvae.pt",
        "b1192e3e6301dee5ee3dac37d411f82141ee1a8764707f0ea5b7746052342d44",
    ),
    pinned(
        "offset_head.pt",
        "b9ab60321ffa1026813b4cb79eba7a9d224ccd77e01e6b2c84fd29cad301c9df",
    ),
    pinned(
        "tflow.pt",
        "96cf89e1aeec4576fe61a99dac2db740a9095ba178cb0678c58433e5b2f31520",
    ),
    pinned(
        "tvae.pt",
        "b109bcf2bc42abea89a3563e3fefa9509f9cd523501d5c62d78108380a3db17c",
    ),
    pinned(
        "voxel_encoder.pt",
        "c304e36651f2a8c63d5b30d0716a4a8ab4ef505fe39311d060e04e5ab253d4ce",
    ),
];
const BIREFNET: &[File] = &[
    text("config.json"),
    pinned(
        "model.safetensors",
        "9ab37426bf4de0567af6b5d21b16151357149139362e6e8992021b8ce356a154",
    ),
    text("BiRefNet_config.py"),
    text("birefnet.py"),
];
const TRIPOSG: &[File] = &[
    text("model_index.json"),
    text("feature_extractor_dinov2/preprocessor_config.json"),
    text("image_encoder_dinov2/config.json"),
    pinned(
        "image_encoder_dinov2/model.safetensors",
        "399fba97a95f22c36834418bc69373364a99af3a1153da1c0fb31db567c92e23",
    ),
    text("scheduler/scheduler_config.json"),
    text("transformer/config.json"),
    pinned(
        "transformer/diffusion_pytorch_model.safetensors",
        "9192b5923f7b605b394192809aa2ceb73bf0f4009674d8e3b999b45bb97d4bf2",
    ),
    text("vae/config.json"),
    pinned(
        "vae/diffusion_pytorch_model.safetensors",
        "a2e667c24927a5a35e5f19fcb4c75890e9399aa966b6db8131d7df733a750c8b",
    ),
];
const GEOSAM2: &[File] = &[pinned(
    "geosam2.pt",
    "2e391c0d9455fe92b69d61cdc94754d9b8081b9b541d09e1b6a3a55ebf6c6de0",
)];
const MOGE: &[File] = &[pinned(
    "model.pt",
    "3eefd4abb2102f38f12b2d1992e5ff15e4923e5431c67dd494afe157e0111cd5",
)];

const TRELLIS_IMAGE: &str = "microsoft/TRELLIS-image-large";
const TRELLIS_IMAGE_REVISION: &str = "25e0d31ffbebe4b5a97464dd851910efc3002d96";
const DINOV3: &[File] = &[
    text("config.json"),
    pinned(
        "model.safetensors",
        "dcb2e45127cccbf1601e5f42fef165eea275c8e5213197e8dcf3f48822718179",
    ),
];

pub(crate) static PIXAL3D_REPO: Repo = Repo {
    id: "TencentARC/Pixal3D",
    revision: "0b31f9160aa400719af409098bff7936a932f726",
    place: Place::HubCache,
    files: PIXAL3D,
};
pub(crate) static PIXAL3D_MULTIVIEW_REPO: Repo = Repo {
    id: "TencentARC/Pixal3D",
    revision: "b0cb2e1b794cab9aa0ac38a95d794a4d9337437f",
    place: Place::HubCache,
    files: PIXAL3D_MULTIVIEW,
};
pub(crate) static DINOV3_REPO: Repo = Repo {
    id: DINO_REPO,
    revision: DINO_REVISION,
    place: Place::HubCache,
    files: DINOV3,
};
pub(crate) static MOGE_REPO: Repo = Repo {
    id: "Ruicheng/moge-2-vitl",
    revision: "39c4d5e957afe587e04eec59dc2bcc3be5ecd968",
    place: Place::HubCache,
    files: MOGE,
};
static TRELLIS2_REPOS: [&Repo; 3] = [
    &Repo {
        id: "microsoft/TRELLIS.2-4B",
        revision: "af44b45f2e35a493886929c6d786e563ec68364d",
        place: Place::Weights("model"),
        files: TRELLIS2,
    },
    &Repo {
        id: TRELLIS_IMAGE,
        revision: TRELLIS_IMAGE_REVISION,
        place: Place::Weights("model/microsoft/TRELLIS-image-large"),
        files: TRELLIS_STRUCTURE_DECODER,
    },
    &Repo {
        id: DINO_REPO,
        revision: DINO_REVISION,
        place: Place::Weights("dinov3"),
        files: DINOV3,
    },
];
static TRELLIS_TEXT_REPOS: [&Repo; 3] = [
    &Repo {
        id: "microsoft/TRELLIS-text-large",
        revision: "4aad9f4a110329a410974d7f41ce5333a9a1fc87",
        place: Place::Weights("model"),
        files: TRELLIS_TEXT,
    },
    &Repo {
        id: TRELLIS_IMAGE,
        revision: TRELLIS_IMAGE_REVISION,
        place: Place::Weights("decoders"),
        files: TRELLIS_DECODERS,
    },
    &Repo {
        id: "openai/clip-vit-large-patch14",
        revision: "32bd64288804d66eefd0ccbe215aa642df71cc41",
        place: Place::Weights("clip"),
        files: CLIP,
    },
];
static LATO2_REPOS: [&Repo; 3] = [
    &Repo {
        id: "0x4c48/LATO.2",
        revision: "c6d7893da011f279325d81d63ac30820f6706f80",
        place: Place::Weights("lato2"),
        files: LATO2,
    },
    &Repo {
        id: TRELLIS_IMAGE,
        revision: TRELLIS_IMAGE_REVISION,
        place: Place::Weights("trellis"),
        files: TRELLIS_IMAGE_STRUCTURE,
    },
    &Repo {
        id: "ZhengPeng7/BiRefNet",
        revision: "e2bf8e4460fc8fa32bba5ea4d94b3233d367b0e4",
        place: Place::Weights("rembg/BiRefNet"),
        files: BIREFNET,
    },
];
static TRIPOSG_REPO: Repo = Repo {
    id: "VAST-AI/TripoSG",
    revision: "2c1c516d22d58db486a058d98d31bb6177344e06",
    place: Place::Weights("model"),
    files: TRIPOSG,
};
static GEOSAM2_REPO: Repo = Repo {
    id: "VAST-AI/GeoSAM2",
    revision: "ba92f5f50418f2fe9af1078448b63176df13b1ee",
    place: Place::Weights(""),
    files: GEOSAM2,
};

const NAF_FILE: &str = "naf_release.pth";
const NAF: Download = Download {
    url: "https://github.com/valeoai/NAF/releases/download/model/naf_release.pth",
    path: NAF_FILE,
    sha256: "c096c1ab2217a5c3ac136365f721685e2201379cb69d509cfb0261183847c98f",
};
const DINOV2: Download = Download {
    url: "https://dl.fbaipublicfiles.com/dinov2/dinov2_vitl14/dinov2_vitl14_reg4_pretrain.pth",
    path: "dinov2/checkpoints/dinov2_vitl14_reg4_pretrain.pth",
    sha256: "36e4deffbaef061a2576705b0c36f93621e2ae20bf6274694821b0b492551b51",
};

fn repos(backend: &Backend) -> &'static [&'static Repo] {
    static PIXAL3D: [&Repo; 2] = [&PIXAL3D_REPO, &DINOV3_REPO];
    static TRIPOSG: [&Repo; 1] = [&TRIPOSG_REPO];
    static GEOSAM2: [&Repo; 1] = [&GEOSAM2_REPO];
    match backend.family {
        Family::Pixal3d => &PIXAL3D,
        Family::Trellis2 => &TRELLIS2_REPOS,
        Family::TripoSg => &TRIPOSG,
        Family::Lato2 => &LATO2_REPOS,
        Family::TrellisText => &TRELLIS_TEXT_REPOS,
        Family::GeoSam2 => &GEOSAM2,
    }
}

fn downloads(backend: &Backend) -> &'static [Download] {
    match backend.family {
        Family::Pixal3d => &[NAF],
        Family::Lato2 => &[DINOV2],
        _ => &[],
    }
}

impl OptionalPackage {
    fn repo(self) -> &'static Repo {
        match self {
            Self::Multiview => &PIXAL3D_MULTIVIEW_REPO,
            Self::Camera => &MOGE_REPO,
        }
    }
}

impl ManagedRuntime {
    fn hub_cache(&self) -> PathBuf {
        self.home().join(".cache/huggingface/hub")
    }

    pub(crate) fn weights(&self) -> PathBuf {
        if self.backend.family == Family::Pixal3d
            && let Some(path) = env::var_os("MESHHARBOR_PIXAL3D_WEIGHTS_DIR")
        {
            return std::path::absolute(&path).unwrap_or_else(|_| path.into());
        }
        if self.backend.family == Family::GeoSam2 {
            // Both backends read the same checkpoint.
            return self.data_root.join("runtimes/geosam2-managed/weights");
        }
        self.root().join("weights")
    }

    /// Where the files of a repository are, installed or not.
    pub(crate) fn repo_directory(&self, repo: &Repo) -> PathBuf {
        match repo.place {
            Place::HubCache => hub_snapshot(&self.hub_cache(), repo.id, repo.revision),
            Place::Weights("") => self.weights(),
            Place::Weights(directory) => self.weights().join(directory),
        }
    }

    /// A real directory that everything downloaded for a repository stays in.
    fn repo_scope(&self, repo: &Repo) -> PathBuf {
        let weights = self.weights();
        match repo.place {
            Place::HubCache => self.home(),
            Place::Weights(_) => weights.parent().expect("below the root").to_path_buf(),
        }
    }

    pub(crate) fn naf_file(&self) -> PathBuf {
        self.weights().join(NAF_FILE)
    }

    pub(crate) fn geosam2_checkpoint(&self) -> PathBuf {
        self.weights().join(GEOSAM2[0].path)
    }

    pub(crate) fn camera_model(&self) -> PathBuf {
        self.repo_directory(&MOGE_REPO).join(MOGE[0].path)
    }

    fn model_files(&self) -> Vec<PathBuf> {
        repos(self.backend)
            .iter()
            .flat_map(|repo| {
                let directory = self.repo_directory(repo);
                repo.files.iter().map(move |file| directory.join(file.path))
            })
            .chain(
                downloads(self.backend)
                    .iter()
                    .map(|file| self.weights().join(file.path)),
            )
            .collect()
    }

    pub(crate) fn missing_model_files(&self) -> Vec<PathBuf> {
        let mut files = self.model_files();
        files.retain(|file| !present(file));
        files
    }

    pub(crate) fn package_ready(&self, package: OptionalPackage) -> bool {
        let directory = self.repo_directory(package.repo());
        self.backend.supports(package)
            && package
                .repo()
                .files
                .iter()
                .all(|file| present(&directory.join(file.path)))
    }

    /// Where model files are, for people who want to find them.
    pub(crate) fn model_paths(&self) -> Vec<PathBuf> {
        let mut paths = Vec::new();
        if repos(self.backend)
            .iter()
            .any(|repo| repo.place == Place::HubCache)
        {
            paths.push(self.hub_cache());
        }
        paths.push(self.weights());
        paths
    }

    /// How many checkpoints an installation can skip.
    pub(super) fn model_cache(&self) -> ModelCache {
        let shared = shared_hub_cache().and_then(|path| path.canonicalize().ok());
        let mut cache = ModelCache::default();
        for repo in repos(self.backend) {
            let directory = self.repo_directory(repo);
            for file in repo.files.iter().filter(|file| file.sha256.is_some()) {
                cache.total_checkpoints += 1;
                if present(&directory.join(file.path)) {
                    cache.local_checkpoints += 1;
                } else if shared
                    .as_deref()
                    .and_then(|hub| shared_file(hub, repo.id, repo.revision, file.path))
                    .is_some()
                {
                    cache.reusable_checkpoints += 1;
                }
            }
        }
        cache
    }

    pub(super) fn install_model_files(
        &self,
        tools: &ModelEnvironment,
        execution: JobExecution<'_>,
    ) -> CoreResult<()> {
        execution.stage("download_models")?;
        self.remove_converted_model()?;
        fs::create_dir_all(self.weights())?;
        for repo in repos(self.backend) {
            self.download_repo(repo, shared_hub_cache().as_deref(), tools, execution)?;
        }
        for file in downloads(self.backend) {
            self.download_file(file, execution)?;
        }
        execution.stage("verify_models")?;
        match self.missing_model_files().first() {
            Some(file) => Err(CoreError::OperationUnavailable(format!(
                "The installation did not produce {}.",
                file.display()
            ))),
            None => Ok(()),
        }
    }

    /// Earlier versions converted the TripoSG checkpoint to a format of their own.
    fn remove_converted_model(&self) -> CoreResult<()> {
        if self.backend.family == Family::TripoSg
            && present(&self.weights().join("model/transformer.safetensors"))
        {
            self.remove_directories(&["weights/model"])?;
        }
        Ok(())
    }

    pub(crate) fn install_package(
        &self,
        package: OptionalPackage,
        execution: JobExecution<'_>,
    ) -> CoreResult<()> {
        if !self.backend.supports(package) {
            return Err(CoreError::InvalidInput(format!(
                "{} does not have this package.",
                self.backend.id
            )));
        }
        self.backend.accelerator.require_host()?;
        self.require_ready()?;
        execution.stage("download_models")?;
        let tools = ModelEnvironment::require(&self.data_root)?;
        self.download_repo(
            package.repo(),
            shared_hub_cache().as_deref(),
            &tools,
            execution,
        )
    }

    /// Link or download the files of a repository that are not there yet, and
    /// check what was added.
    fn download_repo(
        &self,
        repo: &Repo,
        shared_cache: Option<&Path>,
        tools: &ModelEnvironment,
        execution: JobExecution<'_>,
    ) -> CoreResult<()> {
        let directory = self.repo_directory(repo);
        let scope = self.repo_scope(repo);
        let paths = repo.files.iter().map(|file| file.path).collect::<Vec<_>>();
        let before = repo
            .files
            .iter()
            .filter(|file| present(&directory.join(file.path)))
            .map(|file| file.path)
            .collect::<Vec<_>>();
        let link = |execution| {
            link_snapshot_files(
                &scope,
                &directory,
                shared_cache,
                (repo.id, repo.revision),
                &paths,
                // The path of a cached file contains its revision. For the others,
                // the download tool compares the file with the pinned one.
                repo.place == Place::HubCache,
                execution,
            )
        };
        let missing = link(execution)?;
        let added = repo
            .files
            .iter()
            .filter(|file| missing.contains(&file.path) || !before.contains(&file.path));
        if !missing.is_empty() {
            let mut command = self.network_command(tools.hf_cli());
            command
                .env(
                    "HF_TOKEN_PATH",
                    self.backend.accelerator.token_path(&self.data_root),
                )
                .args(["download", repo.id, "--revision", repo.revision])
                .args(&missing)
                .args(["--max-workers", "2"]);
            if repo.place != Place::HubCache {
                command.arg("--local-dir").arg(&directory);
            }
            execution.visible(command, "Could not download pinned model files")?;
        }
        execution.stage("verify_models")?;
        for file in added {
            let path = directory.join(file.path);
            let Some(expected) = file.sha256 else {
                continue;
            };
            if !weight_matches_sha(&path, expected, execution)? {
                // Remove a cached file itself as well as the link to it, but
                // never a file in the shared cache.
                if let Ok(target) = path.canonicalize()
                    && target.starts_with(scope.canonicalize()?)
                {
                    fs::remove_file(target)?;
                }
                let _ = fs::remove_file(&path);
                return Err(CoreError::OperationUnavailable(format!(
                    "{} did not match its SHA-256 and was removed. Install again to download it.",
                    file.path
                )));
            }
        }
        execution.stage("download_models")
    }

    fn download_file(&self, file: &Download, execution: JobExecution<'_>) -> CoreResult<()> {
        let target = self.weights().join(file.path);
        if present(&target) && weight_matches_sha(&target, file.sha256, execution)? {
            return Ok(());
        }
        let directory = target.parent().expect("a file below the weights");
        fs::create_dir_all(directory)?;
        let staged = directory.join(format!(".download-{}", uuid::Uuid::new_v4()));
        let result = (|| {
            let mut command = self.network_command("curl");
            command
                .args(["--disable", "--fail", "--location", "--proto", "=https"])
                .args(["--silent", "--show-error", "--retry", "2", "--output"])
                .arg(&staged)
                .arg(file.url);
            execution.visible(command, "Could not download a pinned checkpoint")?;
            if !weight_matches_sha(&staged, file.sha256, execution)? {
                return Err(CoreError::OperationUnavailable(format!(
                    "{} did not match its SHA-256.",
                    file.path
                )));
            }
            Ok(fs::rename(&staged, &target)?)
        })();
        let _ = fs::remove_file(staged);
        result
    }

    /// Everything that removing the model files deletes. Fails if a path leads
    /// out of the managed directories.
    fn model_entries(&self) -> CoreResult<Vec<LocalEntry>> {
        if !self.is_managed()
            || self.backend.family == Family::Pixal3d
                && env::var_os("MESHHARBOR_PIXAL3D_WEIGHTS_DIR").is_some()
        {
            return Err(crate::model_storage::non_managed_path());
        }
        if !self.is_owned()? {
            // The shared GeoSAM2 checkpoint can exist without this backend.
            if self.backend.family != Family::GeoSam2
                || !crate::model_storage::managed_directory(
                    &self.data_root,
                    &self.owner_directory(),
                )?
            {
                return Ok(Vec::new());
            }
        }
        let root = self.backend.directory();
        let mut targets: Vec<(String, EntryKind)> =
            vec![(format!("{root}/home/.cache/huggingface/xet"), Directory)];
        match self.backend.family {
            Family::GeoSam2 => {
                targets.push(("runtimes/geosam2-managed/weights".into(), Directory));
            }
            Family::Pixal3d => {
                let hub = format!("{root}/home/.cache/huggingface/hub");
                for repo in [&PIXAL3D_REPO, &DINOV3_REPO, &MOGE_REPO] {
                    let name = format!("models--{}", repo.id.replace('/', "--"));
                    targets.push((format!("{hub}/{name}"), Directory));
                    targets.push((format!("{hub}/.locks/{name}"), Directory));
                }
                targets.push((format!("{root}/weights/{NAF_FILE}"), Weight));
                // Files that only earlier versions made.
                for file in [
                    "weights/download-manifest.json",
                    "weights/naf_release.download",
                    "weights/naf_release.safetensors",
                    "weights/.naf_release.safetensors.tmp",
                ] {
                    targets.push((format!("{root}/{file}"), RegularFile));
                }
                targets.push((format!("{hub}/pixal3d-cuda/{NAF_FILE}"), Weight));
                targets.push((
                    format!("{hub}/pixal3d-cuda/naf_release.download"),
                    RegularFile,
                ));
            }
            _ => targets.push((format!("{root}/weights"), Directory)),
        }
        inspect(&self.data_root, &targets)
    }

    fn owner_directory(&self) -> String {
        self.backend
            .owner()
            .map_or_else(|| self.backend.directory(), |(directory, _)| directory)
    }

    /// Whether there are model files that can be removed, or an error if
    /// MeshHarbor does not manage them.
    pub(super) fn has_removable_model_files(&self) -> CoreResult<bool> {
        Ok(!self.model_entries()?.is_empty())
    }

    pub(crate) fn remove_model_files(&self) -> CoreResult<()> {
        remove_entries(self.model_entries()?)
    }
}

#[cfg(all(test, unix))]
mod tests {
    use std::{collections::BTreeSet, os::unix::fs::symlink};

    use super::*;
    use crate::{
        backend::{
            Accelerator, BACKENDS,
            testing::{install_fake, put_file, put_script},
        },
        model_storage::StagedDirectory,
    };

    fn directory() -> StagedDirectory {
        StagedDirectory::create(&env::temp_dir(), "meshharbor-weights-").unwrap()
    }

    #[test]
    fn every_download_is_pinned() {
        let is_hex = |text: &str, length| {
            text.len() == length && text.bytes().all(|byte| byte.is_ascii_hexdigit())
        };
        for backend in BACKENDS {
            let packages = OptionalPackage::ALL
                .into_iter()
                .filter(|package| backend.supports(*package))
                .map(OptionalPackage::repo);
            let runtime = ManagedRuntime::new(Path::new("/data"), backend);
            let mut paths = BTreeSet::new();
            for repo in repos(backend).iter().copied().chain(packages) {
                assert!(is_hex(repo.revision, 40), "{}", repo.id);
                assert!(!repo.files.is_empty());
                let directory = runtime.repo_directory(repo);
                let inside = directory.strip_prefix(runtime.repo_scope(repo)).unwrap();
                assert!(inside.components().next().is_some(), "{}", repo.id);
                for file in repo.files {
                    if repo.place != Place::HubCache {
                        assert!(paths.insert(directory.join(file.path)));
                    }
                    let is_weight = Path::new(file.path).extension().is_some_and(|extension| {
                        !["json", "py", "txt"].iter().any(|text| extension == *text)
                    });
                    assert_eq!(
                        file.sha256.is_some(),
                        is_weight,
                        "{}/{}",
                        repo.id,
                        file.path
                    );
                    assert!(file.sha256.is_none_or(|sha256| is_hex(sha256, 64)));
                }
            }
            for file in downloads(backend) {
                assert!(file.url.starts_with("https://") && is_hex(file.sha256, 64));
            }
        }
    }

    #[test]
    fn removing_models_keeps_the_environment_and_the_account() {
        for id in [
            "pixal3d-mlx",
            "trellis-text-mlx",
            "lato2-cuda",
            "geosam2-mlx",
        ] {
            let root = directory();
            let runtime = install_fake(&root.0, Backend::find(id).unwrap(), "exit 0");
            let token = runtime.home().join(".cache/huggingface/token");
            put_file(&token);
            put_file(&runtime.home().join(".cache/huggingface/xet/chunk"));
            assert!(runtime.has_removable_model_files().unwrap(), "{id}");
            runtime.remove_model_files().unwrap();
            assert!(!runtime.has_removable_model_files().unwrap(), "{id}");
            assert_eq!(
                runtime.missing_model_files().len(),
                runtime.model_files().len(),
                "{id}"
            );
            assert_eq!(runtime.environment_problem(), None);
            assert!(token.is_file());
        }
    }

    #[test]
    fn both_geosam2_backends_use_one_checkpoint() {
        let root = directory();
        let of =
            |accelerator| ManagedRuntime::new(&root.0, Backend::of(Family::GeoSam2, accelerator));
        let (mlx, cuda) = (of(Accelerator::Mlx), of(Accelerator::Cuda));
        assert_eq!(mlx.geosam2_checkpoint(), cuda.geosam2_checkpoint());
        ManagedRuntime::claim_family(&root.0, Family::GeoSam2).unwrap();
        put_file(&mlx.geosam2_checkpoint());
        // The checkpoint alone does not make a backend ready.
        assert!(!mlx.is_ready() && !cuda.is_ready());
        assert!(cuda.missing_model_files().is_empty());
        cuda.remove_model_files().unwrap();
        assert!(!mlx.geosam2_checkpoint().exists());
    }

    #[test]
    fn removal_does_not_follow_links() {
        let root = directory();
        let external = root.0.join("external/model.ckpt");
        put_file(&external);
        let runtime = install_fake(
            &root.0,
            Backend::find("trellis-text-mlx").unwrap(),
            "exit 0",
        );
        // A linked file goes, the file that it leads to stays.
        symlink(&external, runtime.weights().join("linked.ckpt")).unwrap();
        runtime.remove_model_files().unwrap();
        assert!(external.is_file() && !runtime.weights().exists());
        // A linked directory is not removed at all.
        symlink(external.parent().unwrap(), runtime.weights()).unwrap();
        assert!(runtime.remove_model_files().is_err());
        assert!(external.is_file());
    }

    #[test]
    fn a_converted_triposg_checkpoint_makes_room_for_the_original() {
        let root = directory();
        let runtime = install_fake(&root.0, Backend::find("triposg-mlx").unwrap(), "exit 0");
        runtime.remove_converted_model().unwrap();
        assert!(runtime.missing_model_files().is_empty());
        put_file(&runtime.weights().join("model/transformer.safetensors"));
        runtime.remove_converted_model().unwrap();
        assert!(!runtime.weights().join("model").exists());
    }

    /// Two files of which only the checkpoint has a hash, that of "weights".
    static REPO: Repo = Repo {
        id: "owner/model",
        revision: "0123456789012345678901234567890123456789",
        place: Place::Weights("model"),
        files: &[
            pinned(
                "model.safetensors",
                "9a129038d9a00aed0cf6a7ea059ca50a813449061ab87848cf1a13eafdf33b2c",
            ),
            text("config.json"),
        ],
    };

    /// Downloads like the Hugging Face tool, but stops halfway the first time.
    const FAKE_HF: &str = r#"echo "$*" >> "$HOME/hf.log"
[ -z "$HF_TOKEN" ] && [ -n "$HF_TOKEN_PATH" ] || exit 1
for directory; do :; done
if [ ! -e "$directory/.cache/partial" ]; then
    mkdir -p "$directory/.cache" && echo half > "$directory/.cache/partial"
    exit 23
fi
printf '%s' "$(cat "$HOME/contents")" > "$directory/model.safetensors"
echo '{}' > "$directory/config.json"
"#;

    struct Download {
        root: StagedDirectory,
        runtime: ManagedRuntime,
        tools: ModelEnvironment,
    }

    impl Download {
        fn new() -> Self {
            let root = directory();
            let tools = ModelEnvironment::fixture(&root.0.join("tools"));
            put_script(&tools.hf_cli(), FAKE_HF);
            let runtime = ManagedRuntime::new(&root.0, Backend::find("trellis2-mlx").unwrap());
            runtime.claim().unwrap();
            fs::create_dir_all(runtime.weights()).unwrap();
            Self {
                root,
                runtime,
                tools,
            }
        }

        fn run(&self) -> CoreResult<()> {
            self.runtime.download_repo(
                &REPO,
                Some(&self.root.0.join("shared")),
                &self.tools,
                JobExecution::default(),
            )
        }

        fn file(&self, name: &str) -> PathBuf {
            self.runtime.weights().join("model").join(name)
        }

        /// The arguments of the last download.
        fn log(&self) -> String {
            fs::read_to_string(self.runtime.home().join("hf.log")).unwrap_or_default()
        }
    }

    #[test]
    fn a_download_continues_and_is_compared_with_its_hash() {
        let download = Download::new();
        let contents = download.runtime.home().join("contents");
        fs::write(&contents, "something else").unwrap();
        assert!(download.run().is_err());
        assert!(download.file(".cache/partial").is_file());
        let error = download.run().unwrap_err().to_string();
        assert!(error.contains("did not match its SHA-256"), "{error}");
        assert!(!download.file("model.safetensors").exists());

        // The tool compares what is there with the pinned revision, so it is
        // asked for every file.
        fs::write(&contents, "weights").unwrap();
        download.run().unwrap();
        let log = download.log();
        let last = log.lines().last().unwrap();
        assert!(last.contains("model.safetensors config.json"), "{last}");
        assert!(last.contains(REPO.revision));
        assert_eq!(
            fs::read(download.file("model.safetensors")).unwrap(),
            b"weights"
        );
    }

    #[test]
    fn a_wrong_file_in_the_shared_cache_is_not_used_and_not_removed() {
        let download = Download::new();
        let shared = hub_snapshot(&download.root.0.join("shared"), REPO.id, REPO.revision);
        put_file(&shared.join("config.json"));
        put_file(&shared.join("model.safetensors"));
        let error = download.run().unwrap_err().to_string();
        assert!(error.contains("did not match its SHA-256"), "{error}");
        assert!(shared.join("model.safetensors").is_file());
        assert!(
            download
                .file("model.safetensors")
                .symlink_metadata()
                .is_err()
        );
        assert_eq!(download.log(), "");

        fs::write(shared.join("model.safetensors"), "weights").unwrap();
        download.run().unwrap();
        assert!(download.file("model.safetensors").is_symlink());
        assert_eq!(download.log(), "");
    }
}
