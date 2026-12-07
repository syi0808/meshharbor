use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub(crate) enum ModelFormat {
    Glb,
    Gltf,
    Fbx,
    Obj,
    Stl,
    Usdz,
    #[serde(rename = "3mf")]
    ThreeMf,
}

impl ModelFormat {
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

    pub(crate) fn mime(self) -> &'static str {
        match self {
            Self::Glb => "model/gltf-binary",
            Self::Gltf => "model/gltf+json",
            Self::Fbx => "application/vnd.autodesk.fbx",
            Self::Obj => "model/obj",
            Self::Stl => "model/stl",
            Self::Usdz => "model/vnd.usdz+zip",
            Self::ThreeMf => "model/3mf",
        }
    }

    pub(crate) fn delivered_mime(self, bytes: &[u8]) -> &'static str {
        if self == Self::Gltf && bytes.starts_with(b"glTF") {
            Self::Glb.mime()
        } else if matches!(self, Self::Gltf | Self::Obj) && bytes.starts_with(b"PK\x03\x04") {
            "application/zip"
        } else {
            self.mime()
        }
    }
}
