//! A safe door to the libwebp encoder.

use super::textures::{Pixels, Role};
use crate::{CoreError, parallel::Stop};
use libwebp_sys as sys;
use std::ffi::c_int;

/// A lossless image can take many seconds, so libwebp asks whether to go on.
unsafe extern "C" fn go_on(_percent: c_int, picture: *const sys::WebPPicture) -> c_int {
    // SAFETY: `encode` points this at a `Stop` that outlives the encoder call.
    let stop = unsafe { &*(*picture).user_data.cast::<Stop>() };
    stop.check().is_ok().into()
}

pub(super) fn encode(
    pixels: &Pixels,
    role: Role,
    quality: u8,
    stop: &Stop,
) -> Result<Vec<u8>, CoreError> {
    let failed =
        |reason: &str| CoreError::OperationUnavailable(format!("WebP encoding failed ({reason})"));
    let (Ok(width), Ok(height), Ok(stride)) = (
        i32::try_from(pixels.width),
        i32::try_from(pixels.height),
        i32::try_from(u64::from(pixels.width) * 4),
    ) else {
        return Err(failed("the image is too large"));
    };
    assert_eq!(
        pixels.rgba.len() as u64,
        u64::from(pixels.width) * u64::from(pixels.height) * 4
    );
    let mut config = sys::WebPConfig::new().map_err(|()| failed("unsupported libwebp version"))?;
    // Lossy WebP stores color at half resolution, which would mix the channels
    // of a normal or data map. Those only lose their lowest bits.
    if role == Role::Color && quality < 100 {
        config.quality = f32::from(quality);
        config.use_sharp_yuv = 1;
    } else {
        config.lossless = 1;
        config.exact = 1;
        config.quality = 75.0;
        config.near_lossless = if quality < 100 { 60 } else { 100 };
    }
    config.thread_level = 1;

    let mut picture =
        sys::WebPPicture::new().map_err(|()| failed("unsupported libwebp version"))?;
    picture.use_argb = 1;
    picture.width = width;
    picture.height = height;
    picture.progress_hook = Some(go_on);
    picture.user_data = std::ptr::from_ref(stop).cast_mut().cast();
    // SAFETY: the buffer holds `height` rows of `stride` bytes, checked above.
    // libwebp only writes to the picture and the writer, which outlive the calls
    // and are released exactly once below.
    let encoded = unsafe {
        let mut writer = std::mem::zeroed::<sys::WebPMemoryWriter>();
        sys::WebPMemoryWriterInit(&mut writer);
        picture.writer = Some(sys::WebPMemoryWrite);
        picture.custom_ptr = std::ptr::from_mut(&mut writer).cast();
        let encoded = sys::WebPPictureImportRGBA(&mut picture, pixels.rgba.as_ptr(), stride) != 0
            && sys::WebPEncode(&config, &mut picture) != 0;
        let output = if encoded && !writer.mem.is_null() {
            Ok(std::slice::from_raw_parts(writer.mem, writer.size).to_vec())
        } else {
            Err(failed(&format!("{:?}", picture.error_code)))
        };
        sys::WebPPictureFree(&mut picture);
        sys::WebPMemoryWriterClear(&mut writer);
        output
    };
    stop.check()?;
    encoded
}
