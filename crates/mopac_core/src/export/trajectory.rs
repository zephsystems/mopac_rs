//! Streaming Molecular Dynamics Trajectory Writers (Extended XYZ and CHARMM DCD).
//!
//! Licensed under the Apache License, Version 2.0 (the "License").
//!
//! Provides zero-friction streaming serialization for BOMD trajectories readable directly
//! by OVITO, VMD, ChimeraX, MDTraj, and Mol*:
//! - [`ExtendedXyzWriter`]: `Element X Y Z Q_mulliken` with buffered flush every $M$ frames.
//! - [`DcdWriter`]: Standard CHARMM v24 little-endian binary DCD with 4-byte Fortran record markers.

use crate::export::sdf::z_to_symbol;
use crate::reactions::drc::DrcFrame;
use std::io::{self, BufWriter, Seek, SeekFrom, Write};

/// AKMA time unit in femtoseconds ($1\text{ AKMA} = 48.88821291\text{ fs}$, CHARMM/NAMD standard).
pub const AKMA_TIME_UNIT_FS: f64 = 48.88821291;

/// Streaming Extended XYZ trajectory writer (`Element X Y Z Q_mulliken`).
///
/// The 5th column carries the instantaneous NDDO Mulliken partial charge $Q_{\text{Mulliken}}$
/// so OVITO, VMD, and Mol* can render electronic polarization in real time along the trajectory.
pub struct ExtendedXyzWriter<W: Write> {
    writer: BufWriter<W>,
    flush_interval: usize,
    frames_written: usize,
}

impl<W: Write> ExtendedXyzWriter<W> {
    /// Create a new streaming Extended XYZ writer that flushes its `BufWriter` every
    /// `flush_interval.max(1)` frames.
    pub fn new(inner: W, flush_interval: usize) -> Self {
        Self {
            writer: BufWriter::new(inner),
            flush_interval: flush_interval.max(1),
            frames_written: 0,
        }
    }

    /// Number of trajectory frames written so far.
    #[inline]
    pub fn frames_written(&self) -> usize {
        self.frames_written
    }

    /// Write a [`DrcFrame`] in Extended XYZ format (`Element X Y Z Q_mulliken`).
    pub fn write_frame(&mut self, atomic_numbers: &[u8], frame: &DrcFrame) -> io::Result<()> {
        let charges = if frame.mulliken_charges.len() == atomic_numbers.len() {
            Some(frame.mulliken_charges.as_slice())
        } else {
            None
        };
        self.write_raw_frame(
            atomic_numbers,
            &frame.coordinates,
            charges,
            frame.step,
            frame.time_fs,
            frame.potential_energy_ev,
            frame.kinetic_energy_ev,
            frame.temperature_k,
            frame.scf_iterations,
        )
    }

    /// Write raw frame buffers in Extended XYZ format.
    #[allow(clippy::too_many_arguments)]
    pub fn write_raw_frame(
        &mut self,
        atomic_numbers: &[u8],
        coords: &[[f64; 3]],
        mulliken_charges: Option<&[f64]>,
        step: usize,
        time_fs: f64,
        potential_ev: f64,
        kinetic_ev: f64,
        temperature_k: f64,
        scf_iterations: usize,
    ) -> io::Result<()> {
        let natoms = atomic_numbers.len();
        debug_assert_eq!(coords.len(), natoms);

        writeln!(self.writer, "{natoms}")?;
        writeln!(
            self.writer,
            "Properties=species:S:1:pos:R:3:charge:R:1 Time={:.4} Step={} E_pot={:.8} E_kin={:.8} E_tot={:.8} Temp={:.2} ScfIters={}",
            time_fs,
            step,
            potential_ev,
            kinetic_ev,
            potential_ev + kinetic_ev,
            temperature_k,
            scf_iterations
        )?;

        for a in 0..natoms {
            let sym = z_to_symbol(atomic_numbers[a]);
            let [x, y, z] = coords[a];
            let q = mulliken_charges.map(|c| c[a]).unwrap_or(0.0);
            writeln!(self.writer, "{sym:<2} {x:14.8} {y:14.8} {z:14.8} {q:11.6}")?;
        }

        self.frames_written += 1;
        if self.frames_written.is_multiple_of(self.flush_interval) {
            self.writer.flush()?;
        }
        Ok(())
    }

    /// Flush buffered data to the underlying writer.
    pub fn flush(&mut self) -> io::Result<()> {
        self.writer.flush()
    }

    /// Flush and return the underlying writer.
    pub fn into_inner(mut self) -> io::Result<W> {
        self.writer.flush()?;
        self.writer.into_inner().map_err(|e| e.into_error())
    }
}

/// Streaming standard CHARMM v24 binary DCD trajectory writer (`f32` in Ångströms, little-endian,
/// 4-byte Fortran unformatted record markers before and after each block).
pub struct DcdWriter<W: Write + Seek> {
    writer: BufWriter<W>,
    natoms: usize,
    save_interval: i32,
    flush_interval: usize,
    frames_written: i32,
    last_step: i32,
    finished: bool,
}

impl<W: Write + Seek> DcdWriter<W> {
    /// Create a new CHARMM v24 DCD writer and immediately write the 3 standard header blocks
    /// (`CORD` + `ICNTRL[20]`, `TITLE`, and `NATOMS`).
    pub fn new(
        inner: W,
        natoms: usize,
        dt_fs: f64,
        save_interval: usize,
        n_dof: usize,
        flush_interval: usize,
    ) -> io::Result<Self> {
        let mut writer = BufWriter::new(inner);
        let save_i32 = save_interval.max(1) as i32;
        let dt_akma = (dt_fs / AKMA_TIME_UNIT_FS) as f32;

        // Block 1: Main CHARMM header (84 bytes payload = 4 magic + 20 * 4 ICNTRL)
        let mut icntrl = [0i32; 20];
        icntrl[0] = 0; // NSET (patched on finish)
        icntrl[1] = 0; // ISTRT (starting timestep)
        icntrl[2] = save_i32; // NSAVC (steps between frames)
        icntrl[3] = 0; // NSTEP (patched on finish)
        icntrl[7] = n_dof as i32; // NDEGF (degrees of freedom)
        icntrl[9] = dt_akma.to_bits() as i32; // DELTA (32-bit float in AKMA units)
        icntrl[10] = 0; // No crystal/unit-cell block
        icntrl[19] = 24; // CHARMM version 24 (little-endian 32-bit DELTA convention)

        writer.write_all(&84i32.to_le_bytes())?;
        writer.write_all(b"CORD")?;
        for &val in &icntrl {
            writer.write_all(&val.to_le_bytes())?;
        }
        writer.write_all(&84i32.to_le_bytes())?;

        // Block 2: Title block (4 bytes ntitle + 2 * 80 bytes space-padded ASCII cards = 164 bytes)
        let title1 = format!(
            "{:<80}",
            "REMARKS Created by mopac-rs BOMD (versorc-math Cl(3,0)+Cl(4,1))"
        );
        let title2 = format!(
            "{:<80}",
            "REMARKS Standard CHARMM v24 DCD trajectory in Angstroms (f32 LE)"
        );
        let title_bytes = 4i32 + 2 * 80;
        writer.write_all(&title_bytes.to_le_bytes())?;
        writer.write_all(&2i32.to_le_bytes())?;
        writer.write_all(&title1.as_bytes()[..80])?;
        writer.write_all(&title2.as_bytes()[..80])?;
        writer.write_all(&title_bytes.to_le_bytes())?;

        // Block 3: Number of atoms (4 bytes payload)
        writer.write_all(&4i32.to_le_bytes())?;
        writer.write_all(&(natoms as i32).to_le_bytes())?;
        writer.write_all(&4i32.to_le_bytes())?;
        writer.flush()?;

        Ok(Self {
            writer,
            natoms,
            save_interval: save_i32,
            flush_interval: flush_interval.max(1),
            frames_written: 0,
            last_step: 0,
            finished: false,
        })
    }

    /// Number of frames written so far.
    #[inline]
    pub fn frames_written(&self) -> usize {
        self.frames_written as usize
    }

    /// Append a [`DrcFrame`] to the binary DCD stream (3 Fortran blocks: X, Y, Z in `f32` LE).
    pub fn write_frame(&mut self, frame: &DrcFrame) -> io::Result<()> {
        self.write_coords(&frame.coordinates, frame.step)
    }

    /// Append raw Cartesian coordinates (`Å`) to the binary DCD stream.
    pub fn write_coords(&mut self, coords: &[[f64; 3]], step: usize) -> io::Result<()> {
        if coords.len() != self.natoms {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "DCD atom count mismatch: expected {}, got {}",
                    self.natoms,
                    coords.len()
                ),
            ));
        }

        let rec_len = (self.natoms * 4) as i32;
        let rec_bytes = rec_len.to_le_bytes();

        // X block
        self.writer.write_all(&rec_bytes)?;
        for c in coords {
            self.writer.write_all(&(c[0] as f32).to_le_bytes())?;
        }
        self.writer.write_all(&rec_bytes)?;

        // Y block
        self.writer.write_all(&rec_bytes)?;
        for c in coords {
            self.writer.write_all(&(c[1] as f32).to_le_bytes())?;
        }
        self.writer.write_all(&rec_bytes)?;

        // Z block
        self.writer.write_all(&rec_bytes)?;
        for c in coords {
            self.writer.write_all(&(c[2] as f32).to_le_bytes())?;
        }
        self.writer.write_all(&rec_bytes)?;

        self.frames_written += 1;
        self.last_step = step as i32;
        if (self.frames_written as usize).is_multiple_of(self.flush_interval) {
            self.writer.flush()?;
        }
        Ok(())
    }

    /// Patch `NSET` (byte offset 8) and `NSTEP` (byte offset 20) in the CHARMM header and flush.
    pub fn finish(&mut self) -> io::Result<()> {
        self.writer.flush()?;
        let end_pos = self.writer.stream_position()?;

        // Byte layout of Block 1: [0..4]=84, [4..8]="CORD", [8..12]=icntrl[0] (NSET),
        // [12..16]=icntrl[1] (ISTRT), [16..20]=icntrl[2] (NSAVC), [20..24]=icntrl[3] (NSTEP)
        self.writer.seek(SeekFrom::Start(8))?;
        self.writer.write_all(&self.frames_written.to_le_bytes())?;

        let nstep = self
            .last_step
            .max(self.frames_written.saturating_sub(1) * self.save_interval);
        self.writer.seek(SeekFrom::Start(20))?;
        self.writer.write_all(&nstep.to_le_bytes())?;

        self.writer.seek(SeekFrom::Start(end_pos))?;
        self.writer.flush()?;
        self.finished = true;
        Ok(())
    }

    /// Finalize header metadata and return the underlying writer.
    pub fn into_inner(mut self) -> io::Result<W> {
        if !self.finished {
            self.finish()?;
        }
        self.writer.into_inner().map_err(|e| e.into_error())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn test_extended_xyz_and_charmm_dcd_roundtrip_format() {
        let z = [8u8, 1, 1];
        let frame0 = DrcFrame {
            step: 0,
            time_fs: 0.0,
            potential_energy_ev: -348.5,
            kinetic_energy_ev: 0.12,
            total_energy_ev: -348.38,
            temperature_k: 300.0,
            scf_iterations: 12,
            coordinates: vec![[0.0, 0.0, 0.0], [0.957, 0.0, 0.0], [-0.24, 0.927, 0.0]],
            velocities: vec![[0.0; 3]; 3],
            forces: vec![[0.0; 3]; 3],
            mulliken_charges: vec![-0.42, 0.21, 0.21],
        };
        let frame1 = DrcFrame {
            step: 5,
            time_fs: 2.5,
            potential_energy_ev: -348.48,
            kinetic_energy_ev: 0.10,
            total_energy_ev: -348.38,
            temperature_k: 295.0,
            scf_iterations: 3,
            coordinates: vec![[0.01, 0.0, 0.0], [0.96, 0.02, 0.0], [-0.23, 0.93, 0.01]],
            velocities: vec![[0.0; 3]; 3],
            forces: vec![[0.0; 3]; 3],
            mulliken_charges: vec![-0.418, 0.209, 0.209],
        };

        // 1. Extended XYZ check (5 columns: Element X Y Z Q_mulliken)
        let mut xyz_writer = ExtendedXyzWriter::new(Vec::<u8>::new(), 2);
        xyz_writer.write_frame(&z, &frame0).unwrap();
        xyz_writer.write_frame(&z, &frame1).unwrap();
        assert_eq!(xyz_writer.frames_written(), 2);
        let xyz_text = String::from_utf8(xyz_writer.into_inner().unwrap()).unwrap();
        let lines: Vec<&str> = xyz_text.lines().collect();
        assert_eq!(lines.len(), 10); // 2 frames * (2 header + 3 atom lines)
        assert_eq!(lines[0], "3");
        assert!(lines[1].contains("Properties=species:S:1:pos:R:3:charge:R:1"));
        assert!(lines[1].contains("ScfIters=12"));
        let cols: Vec<&str> = lines[2].split_whitespace().collect();
        assert_eq!(cols.len(), 5);
        assert_eq!(cols[0], "O");
        assert!((cols[4].parse::<f64>().unwrap() - (-0.42)).abs() < 1e-6);

        // 2. Standard CHARMM v24 DCD binary layout check
        let cursor = Cursor::new(Vec::<u8>::new());
        let mut dcd = DcdWriter::new(cursor, 3, 0.5, 5, 3, 2).unwrap();
        dcd.write_frame(&frame0).unwrap();
        dcd.write_frame(&frame1).unwrap();
        let bytes = dcd.into_inner().unwrap().into_inner();

        let read_i32 = |off: usize| -> i32 {
            i32::from_le_bytes(bytes[off..off + 4].try_into().unwrap())
        };
        let read_f32 = |off: usize| -> f32 {
            f32::from_le_bytes(bytes[off..off + 4].try_into().unwrap())
        };

        // Block 1: 84 + "CORD" + 20 i32s + 84 = 92 bytes
        assert_eq!(read_i32(0), 84);
        assert_eq!(&bytes[4..8], b"CORD");
        assert_eq!(read_i32(8), 2); // NSET = 2 frames
        assert_eq!(read_i32(16), 5); // NSAVC = 5
        assert_eq!(read_i32(20), 5); // NSTEP = 5
        assert_eq!(read_i32(36), 3); // NDEGF = 3
        let dt_akma = f32::from_bits(read_i32(44) as u32);
        assert!((dt_akma as f64 * AKMA_TIME_UNIT_FS - 0.5).abs() < 1e-5);
        assert_eq!(read_i32(84), 24); // CHARMM v24
        assert_eq!(read_i32(88), 84); // closing record marker

        // Block 2: Title block (offset 92..264 = 172 bytes)
        assert_eq!(read_i32(92), 164);
        assert_eq!(read_i32(96), 2);
        assert_eq!(read_i32(260), 164);

        // Block 3: NATOMS (offset 264..276 = 12 bytes)
        assert_eq!(read_i32(264), 4);
        assert_eq!(read_i32(268), 3);
        assert_eq!(read_i32(272), 4);

        // Frame 0: 3 blocks of (4 + 3*4 + 4) = 20 bytes each = 60 bytes (offset 276..336)
        assert_eq!(read_i32(276), 12);
        assert!((read_f32(280) - 0.0).abs() < 1e-6);
        assert!((read_f32(284) - 0.957).abs() < 1e-6);
        assert!((read_f32(288) - (-0.24)).abs() < 1e-6);
        assert_eq!(read_i32(292), 12);

        // Frame 1: offset 336..396 (total 396 bytes)
        assert_eq!(bytes.len(), 276 + 2 * 60);
        assert_eq!(read_i32(336), 12);
        assert!((read_f32(340) - 0.01).abs() < 1e-6);
        assert_eq!(read_i32(392), 12);
    }
}
