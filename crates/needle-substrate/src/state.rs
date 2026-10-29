//! The substrate's exact RAM: 16 u64 registers, a flag byte, and a carry
//! slot. Serializable to/from a firmware blob so machine state can be saved
//! and restored across turns (the KV cache is windowed and cannot hold it).

pub const NREGS: usize = 16;

/// FLAG_ZERO / FLAG_SIGN / FLAG_CARRY / FLAG_DIVZERO
pub const FLAG_ZERO: u8 = 1;
pub const FLAG_SIGN: u8 = 2;
pub const FLAG_CARRY: u8 = 4;
pub const FLAG_DIVZERO: u8 = 8;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct State {
    pub regs: [u64; NREGS],
    pub flags: u8,
    /// top carry-out of the last multi-digit operation (the 65th bit)
    pub carry: u64,
}

const FIRMWARE_MAGIC: &[u8; 4] = b"NSST";
const FIRMWARE_LEN: usize = 4 + 1 + 1 + 2 + NREGS * 8 + 8;

impl Default for State {
    fn default() -> Self {
        State {
            regs: [0; NREGS],
            flags: FLAG_ZERO,
            carry: 0,
        }
    }
}

impl State {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn set_flag(&mut self, f: u8, on: bool) {
        if on {
            self.flags |= f;
        } else {
            self.flags &= !f;
        }
    }

    pub fn flag(&self, f: u8) -> bool {
        self.flags & f != 0
    }

    /// Serialize to the firmware blob (little-endian, fixed layout).
    pub fn to_firmware(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(FIRMWARE_LEN);
        out.extend_from_slice(FIRMWARE_MAGIC);
        out.push(1); // format version
        out.push(self.flags);
        out.extend_from_slice(&[0u8; 2]); // reserved
        for r in &self.regs {
            out.extend_from_slice(&r.to_le_bytes());
        }
        out.extend_from_slice(&self.carry.to_le_bytes());
        out
    }

    pub fn from_firmware(blob: &[u8]) -> Result<Self, String> {
        if blob.len() != FIRMWARE_LEN {
            return Err(format!(
                "firmware blob is {} bytes, expect {FIRMWARE_LEN}",
                blob.len()
            ));
        }
        if &blob[0..4] != FIRMWARE_MAGIC {
            return Err("bad firmware magic".into());
        }
        if blob[4] != 1 {
            return Err(format!("unsupported firmware version {}", blob[4]));
        }
        let flags = blob[5];
        let mut regs = [0u64; NREGS];
        for (i, r) in regs.iter_mut().enumerate() {
            let at = 8 + i * 8;
            *r = u64::from_le_bytes(blob[at..at + 8].try_into().unwrap());
        }
        let carry = u64::from_le_bytes(
            blob[8 + NREGS * 8..8 + NREGS * 8 + 8]
                .try_into()
                .unwrap(),
        );
        Ok(State { regs, flags, carry })
    }

    pub fn save(&self, path: &std::path::Path) -> Result<(), String> {
        std::fs::write(path, self.to_firmware()).map_err(|e| e.to_string())
    }

    pub fn load(path: &std::path::Path) -> Result<Self, String> {
        let blob = std::fs::read(path).map_err(|e| e.to_string())?;
        Self::from_firmware(&blob)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn firmware_roundtrip() {
        let mut s = State::new();
        s.regs[3] = 0xDEAD_BEEF_CAFE_F00D;
        s.regs[15] = u64::MAX;
        s.flags = FLAG_SIGN | FLAG_CARRY;
        s.carry = 1;
        let blob = s.to_firmware();
        assert_eq!(blob.len(), FIRMWARE_LEN);
        assert_eq!(State::from_firmware(&blob).unwrap(), s);
        assert!(State::from_firmware(&blob[..blob.len() - 1]).is_err());
        let mut bad = blob.clone();
        bad[0] = b'X';
        assert!(State::from_firmware(&bad).is_err());
    }
}
