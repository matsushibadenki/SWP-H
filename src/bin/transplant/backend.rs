#[derive(Default)]
pub struct Backend {
    #[cfg(all(target_os = "macos", feature = "metal"))]
    gpu: Option<gpu::Pipeline>,
}

impl Backend {
    pub fn metal() -> Result<Self, String> {
        #[cfg(all(target_os = "macos", feature = "metal"))]
        return Ok(Self {
            gpu: Some(gpu::Pipeline::open()?),
        });
        #[cfg(not(all(target_os = "macos", feature = "metal")))]
        Err("Metal requires macOS and --features metal".into())
    }

    pub fn multiply(&mut self, a: &[f32], b: &[f32], inner: usize, cols: usize) -> Vec<f32> {
        assert!(inner > 0 && cols > 0 && a.len().is_multiple_of(inner));
        let rows = a.len() / inner;
        assert!(rows > 0 && b.len() == inner * cols);
        #[cfg(all(target_os = "macos", feature = "metal"))]
        if let Some(gpu) = &mut self.gpu {
            return gpu.multiply(a, b, [rows, inner, cols]);
        }
        let mut output = vec![0.; rows * cols];
        for (input, out) in a.chunks_exact(inner).zip(output.chunks_exact_mut(cols)) {
            for (k, &x) in input.iter().enumerate() {
                for (value, &weight) in out.iter_mut().zip(&b[k * cols..(k + 1) * cols]) {
                    *value = x.mul_add(weight, *value);
                }
            }
        }
        output
    }
}

#[cfg(all(target_os = "macos", feature = "metal"))]
mod gpu {
    use std::ffi::{c_char, c_void, CString};
    use std::ptr::NonNull;
    use swph as _; // Link the package's native Metal bridge.

    extern "C" {
        fn swph_open_transplant(source: *const c_char) -> *mut c_void;
        fn swph_transplant_product(
            owner: *mut c_void,
            a: *const f32,
            b: *const f32,
            shape: *const u32,
            out: *mut f32,
        ) -> i32;
        fn swph_close_transplant(owner: *mut c_void);
    }

    pub struct Pipeline(NonNull<c_void>);

    impl Pipeline {
        pub fn open() -> Result<Self, String> {
            let source = CString::new(include_str!("../../../metal/transplant.metal")).unwrap();
            // SAFETY: the bridge compiles the NUL-terminated source synchronously.
            NonNull::new(unsafe { swph_open_transplant(source.as_ptr()) })
                .map(Self)
                .ok_or_else(|| "Metal weight-transfer pipeline unavailable".to_string())
        }

        pub fn multiply(&mut self, a: &[f32], b: &[f32], shape: [usize; 3]) -> Vec<f32> {
            assert!(shape.into_iter().all(|d| (1..=8192).contains(&d)));
            let mut out = vec![0.; shape[0] * shape[2]];
            let shape = shape.map(|d| d as u32);
            // SAFETY: all slices match the bounded shape checked by the caller.
            // The exclusive bridge waits before copying back and retains no pointers.
            let code = unsafe {
                swph_transplant_product(
                    self.0.as_ptr(),
                    a.as_ptr(),
                    b.as_ptr(),
                    shape.as_ptr(),
                    out.as_mut_ptr(),
                )
            };
            assert_eq!(code, 0, "Metal weight-transfer product failed");
            out
        }
    }

    impl Drop for Pipeline {
        fn drop(&mut self) {
            // SAFETY: open returned one retained reference owned by this handle.
            unsafe { swph_close_transplant(self.0.as_ptr()) }
        }
    }
}
