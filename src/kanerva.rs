use numpy::ndarray::{ArrayView1, ArrayView2};

#[derive(Clone, Copy)]
pub enum Metric {
    L2,
    LInf,
}

// L2 skips the square root: squared distances order the prototypes the same way.
fn distance(metric: Metric, u: ArrayView1<f64>, p: ArrayView1<f64>) -> f64 {
    let deltas = u.iter().zip(p.iter()).map(|(a, b)| (a - b).abs());
    match metric {
        Metric::L2 => deltas.map(|d| d * d).sum(),
        Metric::LInf => deltas.fold(0.0, f64::max),
    }
}

pub fn nearest_into(
    u: ArrayView1<f64>,
    prototypes: ArrayView2<f64>,
    metric: Metric,
    k: usize,
    out: &mut [i64],
) {
    let distances: Vec<f64> = prototypes
        .rows()
        .into_iter()
        .map(|p| distance(metric, u, p))
        .collect();

    // ties go to the lower index, so the chosen set is deterministic
    let mut order: Vec<usize> = (0..distances.len()).collect();
    order.select_nth_unstable_by(k - 1, |&a, &b| {
        distances[a].total_cmp(&distances[b]).then(a.cmp(&b))
    });
    order.truncate(k);
    order.sort_unstable();

    for (o, idx) in out.iter_mut().zip(order) {
        *o = idx as i64;
    }
}

#[cfg(test)]
mod tests {
    use numpy::ndarray::array;

    use super::{Metric, nearest_into};

    fn nearest(
        u: &[f64],
        prototypes: &numpy::ndarray::Array2<f64>,
        metric: Metric,
        k: usize,
    ) -> Vec<i64> {
        let mut out = vec![0i64; k];
        nearest_into(
            numpy::ndarray::ArrayView1::from(u),
            prototypes.view(),
            metric,
            k,
            &mut out,
        );
        out
    }

    #[test]
    fn l2_selects_smallest_euclidean_distances() {
        // squared distances from the origin: 4.0, 6.25, 4.84 -> nearest two are 1 and 2
        let prototypes = array![[2.0, 2.0], [2.5, 0.0], [0.0, 2.2]];
        assert_eq!(nearest(&[0.0, 0.0], &prototypes, Metric::L2, 2), vec![1, 2]);
    }

    #[test]
    fn linf_selects_smallest_max_coordinate_distances() {
        // Chebyshev distances from the origin: 2.0, 2.5, 2.2 -> nearest two are 0 and 2
        let prototypes = array![[2.0, 2.0], [2.5, 0.0], [0.0, 2.2]];
        assert_eq!(
            nearest(&[0.0, 0.0], &prototypes, Metric::LInf, 2),
            vec![0, 2]
        );
    }

    #[test]
    fn ties_at_the_cut_go_to_the_lower_index() {
        // all four prototypes are at L2 distance 1 from the origin
        let prototypes = array![[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]];
        assert_eq!(nearest(&[0.0, 0.0], &prototypes, Metric::L2, 2), vec![0, 1]);
    }

    #[test]
    fn k_equal_to_prototype_count_returns_every_index() {
        let prototypes = array![[5.0, 5.0], [0.0, 1.0], [3.0, 0.0]];
        assert_eq!(
            nearest(&[0.0, 0.0], &prototypes, Metric::LInf, 3),
            vec![0, 1, 2]
        );
    }

    #[test]
    fn indices_are_ascending_even_when_nearest_is_last() {
        let prototypes = array![[9.0, 9.0], [8.0, 8.0], [0.5, 0.5]];
        assert_eq!(nearest(&[0.0, 0.0], &prototypes, Metric::L2, 1), vec![2]);
        assert_eq!(nearest(&[0.0, 0.0], &prototypes, Metric::L2, 2), vec![1, 2]);
    }
}
