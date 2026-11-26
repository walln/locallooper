use std::ffi::c_void;
use std::fs;
use std::path::Path;
use std::ptr;

pub const VISION_PATCH_SIZE: usize = 20;
pub const VISION_MERGE_SIZE: usize = 2;
pub const VISION_ALIGN: usize = VISION_PATCH_SIZE * VISION_MERGE_SIZE;
pub const VISION_MAX_TOKENS: usize = 4096;
pub const VISION_MAX_PIXELS: usize = VISION_MAX_TOKENS * VISION_ALIGN * VISION_ALIGN;

/// Decoded top-down RGB8 image buffer.
#[derive(Clone)]
pub struct RgbImage {
    pub width: usize,
    pub height: usize,
    pub rgb: Vec<u8>,
}

/// Preprocessed Inkling-2-Mini patch tensor ready for the Metal vision encoder.
pub struct PreprocessedImage {
    pub patches: Vec<f32>,
    pub grid_w: usize,
    pub grid_h: usize,
    pub n_tokens_x: usize,
    pub n_tokens_y: usize,
    pub orig_w: usize,
    pub orig_h: usize,
}

impl PreprocessedImage {
    /// Number of raw 20x20 patches fed into the ViT (excluding CLS).
    pub fn n_patches(&self) -> usize {
        self.grid_w * self.grid_h
    }

    /// Number of merged 2304-dim visual tokens emitted for the language model.
    pub fn n_output_tokens(&self) -> usize {
        self.n_tokens_x * self.n_tokens_y
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct CGPoint {
    x: f64,
    y: f64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct CGSize {
    width: f64,
    height: f64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct CGRect {
    origin: CGPoint,
    size: CGSize,
}

#[link(name = "CoreFoundation", kind = "framework")]
extern "C" {
    fn CFDataCreate(allocator: *const c_void, bytes: *const u8, length: isize) -> *const c_void;
    fn CFRelease(cf: *const c_void);
}

#[link(name = "ImageIO", kind = "framework")]
extern "C" {
    fn CGImageSourceCreateWithData(data: *const c_void, options: *const c_void) -> *const c_void;
    fn CGImageSourceCreateImageAtIndex(
        src: *const c_void,
        index: usize,
        options: *const c_void,
    ) -> *const c_void;
}

#[link(name = "CoreGraphics", kind = "framework")]
extern "C" {
    fn CGImageGetWidth(image: *const c_void) -> usize;
    fn CGImageGetHeight(image: *const c_void) -> usize;
    fn CGImageRelease(image: *const c_void);
    fn CGColorSpaceCreateDeviceRGB() -> *const c_void;
    fn CGColorSpaceRelease(space: *const c_void);
    fn CGBitmapContextCreate(
        data: *mut c_void,
        width: usize,
        height: usize,
        bits_per_component: usize,
        bytes_per_row: usize,
        space: *const c_void,
        bitmap_info: u32,
    ) -> *const c_void;
    fn CGContextSetRGBFillColor(ctx: *const c_void, r: f64, g: f64, b: f64, a: f64);
    fn CGContextFillRect(ctx: *const c_void, rect: CGRect);
    fn CGContextDrawImage(ctx: *const c_void, rect: CGRect, image: *const c_void);
    fn CGContextRelease(ctx: *const c_void);
}

const K_CG_IMAGE_ALPHA_PREMULTIPLIED_LAST: u32 = 1;
const K_CG_BITMAP_BYTE_ORDER_32_BIG: u32 = 4 << 12;

/// Compute a stable 64-bit FNV-1a content hash for image prefix-cache keys.
pub fn fnv1a_hash64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// Resolve an OpenAI `image_url` string (`data:image/...;base64,...`, `file://`, or local path) into raw bytes.
pub fn load_image_url_bytes(url: &str) -> Result<Vec<u8>, String> {
    let trimmed = url.trim();
    if let Some(rest) = trimmed.strip_prefix("data:") {
        let Some((meta, payload)) = rest.split_once(',') else {
            return Err("malformed data: image URL missing comma".to_string());
        };
        if !meta.to_ascii_lowercase().contains(";base64") {
            return Err("only base64-encoded data: image URLs are supported".to_string());
        }
        return decode_base64(payload);
    }
    if let Some(path_str) = trimmed.strip_prefix("file://") {
        return fs::read(Path::new(path_str))
            .map_err(|e| format!("failed to read image file '{path_str}': {e}"));
    }
    if trimmed.starts_with("http://") || trimmed.starts_with("https://") {
        return Err(
            "remote http(s) image URLs are not fetched by locallooper; pass a data:image/...;base64,... URI or local file path".to_string(),
        );
    }
    fs::read(Path::new(trimmed))
        .map_err(|e| format!("failed to read image path '{trimmed}': {e}"))
}

/// Decode standard or URL-safe Base64 ASCII text (ignoring whitespace) into raw bytes.
pub fn decode_base64(input: &str) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity((input.len() * 3) / 4);
    let mut buf = [0u8; 4];
    let mut count = 0usize;
    let mut pad = 0usize;

    for &b in input.as_bytes() {
        if b.is_ascii_whitespace() {
            continue;
        }
        let val = match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'+' | b'-' => 62,
            b'/' | b'_' => 63,
            b'=' => {
                pad += 1;
                0
            }
            _ => return Err(format!("invalid base64 byte 0x{b:02x}")),
        };
        buf[count] = val;
        count += 1;
        if count == 4 {
            out.push((buf[0] << 2) | (buf[1] >> 4));
            if pad < 2 {
                out.push((buf[1] << 4) | (buf[2] >> 2));
            }
            if pad < 1 {
                out.push((buf[2] << 6) | buf[3]);
            }
            count = 0;
            pad = 0;
        }
    }
    if count == 2 {
        out.push((buf[0] << 2) | (buf[1] >> 4));
    } else if count == 3 {
        out.push((buf[0] << 2) | (buf[1] >> 4));
        out.push((buf[1] << 4) | (buf[2] >> 2));
    } else if count == 1 {
        return Err("truncated base64 input".to_string());
    }
    Ok(out)
}

/// Decode PNG, JPEG, WebP, HEIC, GIF, TIFF, or BMP image bytes into top-down RGB8 using macOS ImageIO.
pub fn decode_image_rgb(bytes: &[u8]) -> Result<RgbImage, String> {
    if bytes.is_empty() {
        return Err("cannot decode empty image buffer".to_string());
    }
    unsafe {
        let cf_data = CFDataCreate(ptr::null(), bytes.as_ptr(), bytes.len() as isize);
        if cf_data.is_null() {
            return Err("CFDataCreate failed".to_string());
        }
        let src = CGImageSourceCreateWithData(cf_data, ptr::null());
        CFRelease(cf_data);
        if src.is_null() {
            return Err("unsupported or corrupt image data".to_string());
        }
        let cg_img = CGImageSourceCreateImageAtIndex(src, 0, ptr::null());
        CFRelease(src);
        if cg_img.is_null() {
            return Err("ImageIO failed to decode image frame 0".to_string());
        }
        let width = CGImageGetWidth(cg_img);
        let height = CGImageGetHeight(cg_img);
        if width == 0 || height == 0 {
            CGImageRelease(cg_img);
            return Err(format!("invalid decoded image dimensions {width}x{height}"));
        }
        let mut rgba = vec![0u8; width * height * 4];
        let cs = CGColorSpaceCreateDeviceRGB();
        if cs.is_null() {
            CGImageRelease(cg_img);
            return Err("CGColorSpaceCreateDeviceRGB failed".to_string());
        }
        let ctx = CGBitmapContextCreate(
            rgba.as_mut_ptr().cast::<c_void>(),
            width,
            height,
            8,
            width * 4,
            cs,
            K_CG_IMAGE_ALPHA_PREMULTIPLIED_LAST | K_CG_BITMAP_BYTE_ORDER_32_BIG,
        );
        CGColorSpaceRelease(cs);
        if ctx.is_null() {
            CGImageRelease(cg_img);
            return Err("CGBitmapContextCreate failed".to_string());
        }
        let rect = CGRect {
            origin: CGPoint { x: 0.0, y: 0.0 },
            size: CGSize {
                width: width as f64,
                height: height as f64,
            },
        };
        CGContextSetRGBFillColor(ctx, 1.0, 1.0, 1.0, 1.0);
        CGContextFillRect(ctx, rect);
        CGContextDrawImage(ctx, rect, cg_img);
        CGContextRelease(ctx);
        CGImageRelease(cg_img);

        let mut rgb = Vec::with_capacity(width * height * 3);
        for px in rgba.chunks_exact(4) {
            rgb.push(px[0]);
            rgb.push(px[1]);
            rgb.push(px[2]);
        }
        Ok(RgbImage { width, height, rgb })
    }
}

fn align_up(v: usize, align: usize) -> usize {
    v.div_ceil(align) * align
}

fn calc_bounded_size(width: usize, height: usize, align: usize, max_pixels: usize) -> (usize, usize) {
    let f = align as f64;
    let round_by = |x: f64| -> usize { ((x / f).round().max(1.0) as usize) * align };
    let floor_by = |x: f64| -> usize { ((x / f).floor().max(1.0) as usize) * align };

    let mut w_bar = align.max(round_by(width as f64));
    let mut h_bar = align.max(round_by(height as f64));
    if w_bar * h_bar > max_pixels {
        let beta = ((height as f64) * (width as f64) / (max_pixels as f64)).sqrt();
        h_bar = align.max(floor_by((height as f64) / beta));
        w_bar = align.max(floor_by((width as f64) / beta));
    }
    (w_bar, h_bar)
}

fn cubic_weight(x: f32) -> f32 {
    let a = -0.75f32;
    let ax = x.abs();
    if ax < 1.0 {
        ((a + 2.0) * ax - (a + 3.0)) * ax * ax + 1.0
    } else if ax < 2.0 {
        ((a * ax - 5.0 * a) * ax + 8.0 * a) * ax - 4.0 * a
    } else {
        0.0
    }
}

fn resize_rgb_bicubic(src: &RgbImage, dst_w: usize, dst_h: usize) -> RgbImage {
    let sw = src.width as f32;
    let sh = src.height as f32;
    let scale_x = sw / (dst_w as f32);
    let scale_y = sh / (dst_h as f32);

    let mut tmp = vec![0.0f32; src.height * dst_w * 3];
    for x in 0..dst_w {
        let cx = (x as f32 + 0.5) * scale_x - 0.5;
        let ix = cx.floor() as isize;
        let mut xs = [0usize; 4];
        let mut ws = [0.0f32; 4];
        let mut wsum = 0.0f32;
        for k in 0..4 {
            let sx = (ix + (k as isize) - 1).clamp(0, (src.width as isize) - 1) as usize;
            let w = cubic_weight(cx - (ix + (k as isize) - 1) as f32);
            xs[k] = sx;
            ws[k] = w;
            wsum += w;
        }
        let inv = if wsum.abs() > 1e-6 { 1.0 / wsum } else { 1.0 };
        for w in &mut ws {
            *w *= inv;
        }
        for y in 0..src.height {
            let row_src = y * src.width * 3;
            let dst_off = (y * dst_w + x) * 3;
            for c in 0..3 {
                let mut acc = 0.0f32;
                for k in 0..4 {
                    acc += ws[k] * (src.rgb[row_src + xs[k] * 3 + c] as f32);
                }
                tmp[dst_off + c] = acc;
            }
        }
    }

    let mut out = vec![0u8; dst_w * dst_h * 3];
    for y in 0..dst_h {
        let cy = (y as f32 + 0.5) * scale_y - 0.5;
        let iy = cy.floor() as isize;
        let mut ys = [0usize; 4];
        let mut ws = [0.0f32; 4];
        let mut wsum = 0.0f32;
        for k in 0..4 {
            let sy = (iy + (k as isize) - 1).clamp(0, (src.height as isize) - 1) as usize;
            let w = cubic_weight(cy - (iy + (k as isize) - 1) as f32);
            ys[k] = sy;
            ws[k] = w;
            wsum += w;
        }
        let inv = if wsum.abs() > 1e-6 { 1.0 / wsum } else { 1.0 };
        for w in &mut ws {
            *w *= inv;
        }
        for x in 0..dst_w {
            let dst_off = (y * dst_w + x) * 3;
            for c in 0..3 {
                let mut acc = 0.0f32;
                for k in 0..4 {
                    acc += ws[k] * tmp[(ys[k] * dst_w + x) * 3 + c];
                }
                out[dst_off + c] = acc.round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    RgbImage {
        width: dst_w,
        height: dst_h,
        rgb: out,
    }
}

/// Preprocess an RGB8 image for `inkling2v`: bound pixels, pad with `-1.0`, normalize, and pack `20x20` patches.
pub fn preprocess_inkling2_image(
    input: &RgbImage,
    mean: [f32; 3],
    std: [f32; 3],
) -> PreprocessedImage {
    let orig_w = input.width;
    let orig_h = input.height;
    let aligned_orig_w = align_up(orig_w, VISION_ALIGN);
    let aligned_orig_h = align_up(orig_h, VISION_ALIGN);
    let resized = if aligned_orig_w * aligned_orig_h > VISION_MAX_PIXELS {
        let (tw, th) = calc_bounded_size(orig_w, orig_h, VISION_ALIGN, VISION_MAX_PIXELS);
        Some(resize_rgb_bicubic(input, tw, th))
    } else {
        None
    };
    let img = resized.as_ref().unwrap_or(input);
    let width = align_up(img.width, VISION_ALIGN);
    let height = align_up(img.height, VISION_ALIGN);
    let grid_w = width / VISION_PATCH_SIZE;
    let grid_h = height / VISION_PATCH_SIZE;
    let n_patches = grid_w * grid_h;

    let mean255 = [mean[0] * 255.0, mean[1] * 255.0, mean[2] * 255.0];
    let inv_std255 = [
        1.0 / (std[0] * 255.0),
        1.0 / (std[1] * 255.0),
        1.0 / (std[2] * 255.0),
    ];
    let pad_norm = [
        (-1.0 - mean255[0]) * inv_std255[0],
        (-1.0 - mean255[1]) * inv_std255[1],
        (-1.0 - mean255[2]) * inv_std255[2],
    ];

    let patch_elems = 3 * VISION_PATCH_SIZE * VISION_PATCH_SIZE;
    let mut patches = vec![0.0f32; n_patches * patch_elems];
    for py in 0..grid_h {
        for px in 0..grid_w {
            let p_idx = py * grid_w + px;
            let dst_base = p_idx * patch_elems;
            for ky in 0..VISION_PATCH_SIZE {
                let y = py * VISION_PATCH_SIZE + ky;
                let y_valid = y < img.height;
                for kx in 0..VISION_PATCH_SIZE {
                    let x = px * VISION_PATCH_SIZE + kx;
                    let in_bounds = y_valid && x < img.width;
                    let spatial_off = ky * VISION_PATCH_SIZE + kx;
                    if in_bounds {
                        let src_off = (y * img.width + x) * 3;
                        for c in 0..3 {
                            let v = img.rgb[src_off + c] as f32;
                            patches[dst_base + c * 400 + spatial_off] =
                                (v - mean255[c]) * inv_std255[c];
                        }
                    } else {
                        for c in 0..3 {
                            patches[dst_base + c * 400 + spatial_off] = pad_norm[c];
                        }
                    }
                }
            }
        }
    }

    PreprocessedImage {
        patches,
        grid_w,
        grid_h,
        n_tokens_x: grid_w / VISION_MERGE_SIZE,
        n_tokens_y: grid_h / VISION_MERGE_SIZE,
        orig_w,
        orig_h,
    }
}
