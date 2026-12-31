//! Small, versioned, little-endian model files. Experiment logs contain
//! the seed and round. Loading a model does not rewind the environment.
use super::*;
use std::{
    fs,
    io::{self, Read, Write},
    path::Path,
};

const MAGIC: &[u8; 8] = b"SWPHE8v1";
const SIZE: usize = 8 + 8 + 3 * 4 + BANKS * 2 * 4 * 4 * 8;

impl Model {
    pub(super) fn save(&self, dir: &Path, id: usize) -> io::Result<()> {
        let name = dir.join(format!("step-{id:02}.swph"));
        let tmp = name.with_extension("partial");
        let mut file = fs::File::create(&tmp)?;
        file.write_all(MAGIC)?;
        file.write_all(&self.revision.to_le_bytes())?;
        for cue in self.gate {
            file.write_all(&cue.to_le_bytes())?;
        }
        for b in &self.banks {
            for x in b.offset.iter().chain(&b.slope).flatten() {
                file.write_all(&x.to_le_bytes())?;
            }
        }
        file.sync_all()?;
        fs::rename(tmp, name)
    }

    pub(super) fn load(dir: &Path, id: usize) -> io::Result<Self> {
        let file = fs::File::open(dir.join(format!("step-{id:02}.swph")))?;
        let mut data = Vec::with_capacity(SIZE + 1);
        file.take((SIZE + 1) as u64).read_to_end(&mut data)?;
        Self::decode(&data)
    }

    fn decode(data: &[u8]) -> io::Result<Self> {
        let invalid = || io::Error::new(io::ErrorKind::InvalidData, "invalid SWPH model");
        if data.len() != SIZE || &data[..8] != MAGIC {
            return Err(invalid());
        }
        let revision = u64::from_le_bytes(data[8..16].try_into().unwrap());
        let mut pos = 16;
        let gate = std::array::from_fn(|_| {
            let value = u32::from_le_bytes(data[pos..pos + 4].try_into().unwrap());
            pos += 4;
            value
        });
        if gate.iter().any(|&x| x > 2) {
            return Err(invalid());
        }
        let mut banks = [Bank::ZERO; BANKS];
        for b in &mut banks {
            for x in b.offset.iter_mut().chain(&mut b.slope).flatten() {
                *x = f64::from_le_bytes(data[pos..pos + 8].try_into().unwrap());
                if !x.is_finite() {
                    return Err(invalid());
                }
                pos += 8;
            }
        }
        Ok(Model {
            banks,
            gate,
            revision,
        })
    }
}

#[test]
fn bad_snapshots_are_rejected() {
    let mut data = vec![0; SIZE];
    data[..8].copy_from_slice(MAGIC);
    assert!(Model::decode(&data).is_ok());
    assert!(Model::decode(&data[1..]).is_err());
    data[16] = 3;
    assert!(Model::decode(&data).is_err());
    data[16] = 1;
    data[28..36].copy_from_slice(&f64::NAN.to_le_bytes());
    assert!(Model::decode(&data).is_err());
}
