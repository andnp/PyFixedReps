use numpy::ndarray::{Array1, ArrayView1, ArrayView2};

pub fn gaussian_into(
    x: ArrayView1<f64>,
    centers: ArrayView2<f64>,
    widths: ArrayView1<f64>,
    out: &mut [f64],
) {
    for (o, c) in out.iter_mut().zip(centers.rows()) {
        let sq: f64 = x
            .iter()
            .zip(c.iter())
            .zip(widths.iter())
            .map(|((a, b), w)| {
                let z = (a - b) / w;
                z * z
            })
            .sum();
        *o = (-sq).exp();
    }
}

pub fn gaussian(
    x: ArrayView1<f64>,
    centers: ArrayView2<f64>,
    widths: ArrayView1<f64>,
) -> Array1<f64> {
    let mut out = Array1::zeros(centers.nrows());
    gaussian_into(
        x,
        centers,
        widths,
        out.as_slice_mut()
            .expect("freshly allocated array is contiguous"),
    );
    out
}

#[cfg(test)]
mod tests {
    use numpy::ndarray::array;

    use super::gaussian;

    #[test]
    fn point_on_center_is_one() {
        let centers = array![[0.0, 0.0], [1.0, 2.0]];
        let out = gaussian(
            array![1.0, 2.0].view(),
            centers.view(),
            array![0.5, 0.5].view(),
        );
        assert_eq!(out[1], 1.0);
    }

    #[test]
    fn unit_distance_with_unit_width_is_exp_minus_one() {
        let centers = array![[0.0, 0.0]];
        let out = gaussian(
            array![1.0, 0.0].view(),
            centers.view(),
            array![1.0, 1.0].view(),
        );
        assert!((out[0] - (-1.0f64).exp()).abs() < 1e-12);
    }

    #[test]
    fn output_has_one_entry_per_center() {
        let centers = array![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]];
        let out = gaussian(
            array![0.5, 0.5].view(),
            centers.view(),
            array![1.0, 1.0].view(),
        );
        assert_eq!(out.len(), 3);
    }
}
