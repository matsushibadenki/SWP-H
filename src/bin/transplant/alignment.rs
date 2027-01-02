use super::backend::Backend;
use super::{Matrix, Vector, DIM};

type Double = [[f64; DIM]; DIM];

pub fn identity() -> Matrix {
    std::array::from_fn(|i| std::array::from_fn(|j| f32::from(i == j)))
}

pub fn transpose(matrix: &Matrix) -> Matrix {
    std::array::from_fn(|i| std::array::from_fn(|j| matrix[j][i]))
}

pub fn apply(matrix: &Matrix, vector: &Vector) -> Vector {
    matrix.map(|row| {
        row.iter()
            .zip(vector)
            .fold(0., |y, (&w, &x)| w.mul_add(x, y))
    })
}

pub fn product(backend: &mut Backend, a: &Matrix, b: &Matrix) -> Matrix {
    as_matrix(&backend.multiply(a.as_flattened(), b.as_flattened(), DIM, DIM))
}

pub fn as_matrix(data: &[f32]) -> Matrix {
    assert_eq!(data.len(), DIM * DIM);
    std::array::from_fn(|i| data[i * DIM..(i + 1) * DIM].try_into().unwrap())
}

fn inverse(mut matrix: Double) -> Option<Double> {
    let mut inv = identity().map(|r| r.map(f64::from));
    for i in 0..DIM {
        let p = (i..DIM).max_by(|&a, &b| matrix[a][i].abs().total_cmp(&matrix[b][i].abs()))?;
        matrix.swap(i, p);
        inv.swap(i, p);
        let pivot = matrix[i][i];
        if pivot.abs() < 1e-7 {
            return None;
        }
        for (a, b) in matrix[i].iter_mut().zip(&mut inv[i]) {
            *a /= pivot;
            *b /= pivot;
        }
        let row = matrix[i];
        let inv_row = inv[i];
        for (j, (a, b)) in matrix.iter_mut().zip(&mut inv).enumerate() {
            if i != j {
                let scale = a[i];
                for k in 0..DIM {
                    a[k] -= scale * row[k];
                    b[k] -= scale * inv_row[k];
                }
            }
        }
    }
    Some(inv)
}

fn procrustes(cross: Matrix) -> Option<Matrix> {
    // The orthogonal polar factor maximizes the Procrustes objective. The
    // Newton iteration uses doubles so inversion does not amplify f32 noise.
    let mut q = cross.map(|r| r.map(f64::from));
    for _ in 0..32 {
        let inverse = inverse(q)?;
        let mut change = 0_f64;
        for (i, row) in q.iter_mut().enumerate() {
            for (j, value) in row.iter_mut().enumerate() {
                let next = 0.5 * (*value + inverse[j][i]);
                change = change.max((next - *value).abs());
                *value = next;
            }
        }
        if change < 1e-9 {
            return Some(q.map(|r| r.map(|x| x as f32)));
        }
    }
    None
}

fn permutation(correlation: Matrix) -> Matrix {
    // Exact maximum assignment over the eight axes. Each mask represents
    // the sources already matched to the first popcount(mask) destinations.
    const STATES: usize = 1 << DIM;
    let mut score = [f32::NEG_INFINITY; STATES];
    let mut parent = [0; STATES];
    score[0] = 0.;
    for mask in 0..STATES - 1 {
        let row = &correlation[mask.count_ones() as usize];
        for (j, value) in row.iter().enumerate() {
            if mask & (1 << j) == 0 {
                let next = mask | (1 << j);
                let sum = score[mask] + value;
                if sum > score[next] {
                    score[next] = sum;
                    parent[next] = j;
                }
            }
        }
    }
    let mut result = [[0.; DIM]; DIM];
    let mut mask = STATES - 1;
    for row in result.iter_mut().rev() {
        let j = parent[mask];
        row[j] = 1.;
        mask ^= 1 << j;
    }
    result
}

pub struct Fit {
    pub aligned: Option<Matrix>,
    pub ridge: Matrix,
}

struct Moments {
    cross: Matrix,
    gram: Matrix,
    scale: f32,
}

impl Moments {
    fn collect(backend: &mut Backend, source: &[Vector], target: &[Vector]) -> Self {
        assert_eq!(source.len(), target.len());
        let rows = source.len();
        let columns = |values: &[Vector]| -> Vec<f32> {
            (0..DIM)
                .flat_map(|i| values.iter().map(move |row| row[i]))
                .collect()
        };
        let scale = 1. / rows as f32;
        let mut cross =
            as_matrix(&backend.multiply(&columns(target), source.as_flattened(), rows, DIM));
        cross.iter_mut().flatten().for_each(|x| *x *= scale);
        let gram = as_matrix(&backend.multiply(&columns(source), source.as_flattened(), rows, DIM));
        Self { cross, gram, scale }
    }

    fn permutation(&self, target: &[Vector]) -> Matrix {
        let variances: Vector = std::array::from_fn(|i| target.iter().map(|r| r[i] * r[i]).sum());
        let normalized = std::array::from_fn(|i| {
            std::array::from_fn(|j| {
                self.cross[i][j] / ((variances[i] * self.gram[j][j]).sqrt() * self.scale).max(1e-6)
            })
        });
        permutation(normalized)
    }
}

pub fn fit_unknown(
    backend: &mut Backend,
    source: &[Vector],
    target: &[Vector],
) -> (Matrix, Option<Matrix>) {
    let moments = Moments::collect(backend, source, target);
    (moments.permutation(target), procrustes(moments.cross))
}

pub fn fit(backend: &mut Backend, source: &[Vector], target: &[Vector], rotate: bool) -> Fit {
    let moments = Moments::collect(backend, source, target);
    let Moments { cross, gram, scale } = moments;
    let aligned = if rotate {
        procrustes(cross)
    } else {
        Some(moments.permutation(target))
    };
    let mut gram = gram.map(|r| r.map(|x| f64::from(x * scale)));
    for (i, row) in gram.iter_mut().enumerate() {
        row[i] += 0.02;
    }
    let inv = inverse(gram).expect("regularized Gram matrix is nonsingular");
    let ridge = std::array::from_fn(|i| {
        std::array::from_fn(|j| {
            (0..DIM)
                .map(|k| f64::from(cross[i][k]) * inv[k][j])
                .sum::<f64>() as f32
        })
    });
    Fit { aligned, ridge }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fits_both_mapping_directions_without_using_the_transformation() {
        let mut backend = Backend::default();
        let input = identity();
        let mut perm = identity();
        perm.rotate_left(3);
        let fit_perm = fit(&mut backend, &input, &transpose(&perm), false);
        assert_eq!(fit_perm.aligned, Some(perm));
        let mut rotation = identity();
        rotation[0][0] = 0.6;
        rotation[1][1] = 0.6;
        rotation[0][1] = -0.8;
        rotation[1][0] = 0.8;
        let samples = transpose(&rotation);
        let forward = fit(&mut backend, &input, &samples, true).aligned.unwrap();
        let reverse = fit(&mut backend, &samples, &input, true).aligned.unwrap();
        for (actual, expected) in [(&forward, &rotation), (&reverse, &transpose(&rotation))] {
            assert!(actual
                .as_flattened()
                .iter()
                .zip(expected.as_flattened())
                .all(|(a, b)| (a - b).abs() < 1e-6));
        }
        assert!(
            fit(&mut backend, &[[1.; DIM]; DIM], &[[1.; DIM]; DIM], true)
                .aligned
                .is_none()
        );
    }
}
