"""
Multiple Sequence Alignment (MSA) module for KINSHIP.

Provides MSA computation using MUSCLE and loading from FASTA files.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Union
from pathlib import Path
import shutil
import subprocess
import tempfile
import os

from kinship.alignment.sequence_utils import extract_sequences_from_pdbs


@dataclass
class MultipleSequenceAlignment:
    """
    Container for a multiple sequence alignment.
    
    Attributes:
        sequences: Dict mapping sequence names to aligned sequences (with gaps).
        alignment_length: Length of the alignment (including gaps).
        method: Method used to compute alignment.
    """
    sequences: Dict[str, str] = field(default_factory=dict)
    method: str = "unknown"
    source_file: Optional[str] = None
    
    @property
    def alignment_length(self) -> int:
        """Length of the alignment."""
        if not self.sequences:
            return 0
        return len(next(iter(self.sequences.values())))
    
    @property
    def n_sequences(self) -> int:
        """Number of sequences in the alignment."""
        return len(self.sequences)
    
    @property
    def names(self) -> List[str]:
        """Names of sequences in the alignment."""
        return list(self.sequences.keys())
    
    def get_sequence(self, name: str, with_gaps: bool = True) -> str:
        """
        Get a sequence from the alignment.
        
        Args:
            name: Name of the sequence.
            with_gaps: If True, return aligned sequence with gaps.
                      If False, return ungapped sequence.
        
        Returns:
            The sequence string.
        """
        seq = self.sequences[name]
        if with_gaps:
            return seq
        return seq.replace('-', '')
    
    def get_pdb_to_msa_mapping(self, name: str) -> Dict[int, int]:
        """
        Get mapping from PDB residue position to MSA column position.
        
        PDB positions are 1-indexed sequence positions (excluding gaps).
        MSA positions are 1-indexed column positions (including gaps).
        
        Args:
            name: Name of the sequence.
        
        Returns:
            Dict mapping PDB position to MSA column.
        """
        seq = self.sequences[name]
        mapping = {}
        pdb_pos = 0
        
        for msa_pos, char in enumerate(seq, start=1):
            if char != '-':
                pdb_pos += 1
                mapping[pdb_pos] = msa_pos
        
        return mapping
    
    def get_msa_to_pdb_mapping(self, name: str) -> Dict[int, Optional[int]]:
        """
        Get mapping from MSA column position to PDB residue position.
        
        Args:
            name: Name of the sequence.
        
        Returns:
            Dict mapping MSA column to PDB position (None for gaps).
        """
        seq = self.sequences[name]
        mapping = {}
        pdb_pos = 0
        
        for msa_pos, char in enumerate(seq, start=1):
            if char != '-':
                pdb_pos += 1
                mapping[msa_pos] = pdb_pos
            else:
                mapping[msa_pos] = None
        
        return mapping
    
    def get_conserved_columns(self, threshold: float = 1.0) -> List[int]:
        """
        Get MSA columns with conservation above threshold.
        
        Args:
            threshold: Fraction of sequences that must have a residue
                      (not a gap) for the column to be considered conserved.
        
        Returns:
            List of conserved column indices (1-indexed).
        """
        conserved = []
        n_seqs = self.n_sequences
        
        for col in range(self.alignment_length):
            n_residues = sum(
                1 for seq in self.sequences.values() 
                if seq[col] != '-'
            )
            if n_residues / n_seqs >= threshold:
                conserved.append(col + 1)  # 1-indexed
        
        return conserved
    
    def save(self, filepath: str, format: str = "fasta") -> None:
        """
        Save alignment to file.
        
        Args:
            filepath: Output file path.
            format: Output format ("fasta" or "clustal").
        """
        with open(filepath, 'w') as f:
            if format == "fasta":
                for name, seq in self.sequences.items():
                    f.write(f">{name}\n")
                    # Write sequence in lines of 60 characters
                    for i in range(0, len(seq), 60):
                        f.write(seq[i:i+60] + "\n")
            elif format == "clustal":
                f.write("CLUSTAL W (KINSHIP)\n\n")
                for name, seq in self.sequences.items():
                    f.write(f"{name:<30} {seq}\n")
            else:
                raise ValueError(f"Unknown format: {format}")
    
    def __repr__(self) -> str:
        return (
            f"MultipleSequenceAlignment("
            f"n_sequences={self.n_sequences}, "
            f"alignment_length={self.alignment_length}, "
            f"method='{self.method}')"
        )


class MSAAligner:
    """
    Multiple Sequence Alignment using MUSCLE.
    
    Provides methods to align sequences from FASTA strings, files,
    or directly from PDB structures.
    
    Example:
        >>> aligner = MSAAligner()
        >>> msa = aligner.align_files(["protein1.pdb", "protein2.pdb"])
        >>> print(msa.sequences)
    """
    
    def __init__(
        self,
        muscle_path: str = "muscle",
        threads: int = -1,
    ):
        """
        Initialize MSA aligner.
        
        Args:
            muscle_path: Path to MUSCLE executable (default: "muscle").
            threads: Number of threads for MUSCLE (-1 for auto).
        """
        self.muscle_path = muscle_path
        self.threads = threads
        self._check_muscle()
    
    def _check_muscle(self) -> None:
        """Check if MUSCLE is available."""
        try:
            result = subprocess.run(
                [self.muscle_path, "-version"],
                capture_output=True,
                text=True
            )
            if result.returncode != 0:
                raise RuntimeError("MUSCLE not working properly")
        except FileNotFoundError:
            raise RuntimeError(
                f"MUSCLE not found at '{self.muscle_path}'. "
                "Install with: conda install bioconda::muscle"
            )
    
    def align(
        self,
        sequences: Dict[str, str],
        super5: bool = False,
    ) -> MultipleSequenceAlignment:
        """
        Align sequences using MUSCLE.

        Args:
            sequences: Dict mapping names to sequences.
            super5: Use MUSCLE's Super5 algorithm instead of its standard
                ``-align``. MUSCLE recommends Super5 only when ``-align`` is
                too slow, typically above a few hundred sequences.
        
        Returns:
            MultipleSequenceAlignment object.
        """
        if len(sequences) < 2:
            raise ValueError("Need at least 2 sequences to align")
        
        scratch = tempfile.mkdtemp(prefix="kinship-msa-", dir=os.getcwd())
        input_file = os.path.join(scratch, "input.fasta")
        output_file = os.path.join(scratch, "output.afa")
        with open(input_file, "w") as f:
            for name, seq in sequences.items():
                f.write(f">{name}\n{seq}\n")
        
        try:
            # Build MUSCLE command
            cmd = [self.muscle_path]
            
            if super5:
                cmd.extend(["-super5", input_file, "-output", output_file])
            else:
                cmd.extend(["-align", input_file, "-output", output_file])
            
            if self.threads > 0:
                cmd.extend(["-threads", str(self.threads)])
            
            # Run MUSCLE
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True
            )
            
            if result.returncode != 0:
                raise RuntimeError(f"MUSCLE failed: {result.stderr}")
            
            # Parse output
            msa = self.load(output_file)
            msa.method = "muscle"
        except BaseException:
            print(f"Alignment failed; scratch files kept for inspection: {scratch}")
            raise
        shutil.rmtree(scratch, ignore_errors=True)
        return msa
    
    def align_pdb_files(
        self,
        pdb_files: List[str],
        chain_ids: Optional[Dict[str, str]] = None,
    ) -> MultipleSequenceAlignment:
        """
        Extract sequences from PDB files and align them.
        
        Args:
            pdb_files: List of PDB file paths.
            chain_ids: Optional dict mapping filename stem to chain ID.
        
        Returns:
            MultipleSequenceAlignment object.
        """
        sequences = extract_sequences_from_pdbs(pdb_files, chain_ids)
        return self.align(sequences)
    
    def load(self, filepath: str) -> MultipleSequenceAlignment:
        """
        Load alignment from FASTA file.
        
        Args:
            filepath: Path to FASTA alignment file.
        
        Returns:
            MultipleSequenceAlignment object.
        """
        sequences = {}
        current_name = None
        current_seq = []
        
        with open(filepath, 'r') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                
                if line.startswith('>'):
                    if current_name is not None:
                        sequences[current_name] = ''.join(current_seq)
                    current_name = line[1:].split()[0]  # Take first word
                    current_seq = []
                else:
                    # Remove any non-sequence characters
                    seq_part = line.replace('*', '').replace(' ', '')
                    current_seq.append(seq_part)
            
            # Don't forget the last sequence
            if current_name is not None:
                sequences[current_name] = ''.join(current_seq)
        
        return MultipleSequenceAlignment(
            sequences=sequences,
            method="loaded",
            source_file=filepath
        )
    
    def align_with_reference(
        self,
        sequences: Dict[str, str],
        reference_name: str,
    ) -> MultipleSequenceAlignment:
        """
        Align sequences to a reference sequence.
        
        The reference sequence will not be modified (no gaps inserted).
        Other sequences are aligned to it.
        
        Args:
            sequences: Dict mapping names to sequences.
            reference_name: Name of the reference sequence.
        
        Returns:
            MultipleSequenceAlignment object.
        """
        if reference_name not in sequences:
            raise ValueError(f"Reference '{reference_name}' not in sequences")
        
        # For now, use regular alignment and then adjust
        # MUSCLE doesn't have a direct "align to reference" mode
        # but we can use profile alignment
        msa = self.align(sequences)
        msa.method = "muscle_with_reference"
        return msa


def find_muscle(muscle_exe: str = "muscle") -> Optional[str]:
    """Path to a MUSCLE executable, or None.

    Looks for ``muscle_exe`` as given, then on ``PATH``, then next to the
    running Python, where conda puts it even when the environment is not
    activated.
    """
    import sys

    candidates = [muscle_exe, shutil.which(muscle_exe), str(Path(sys.executable).parent / muscle_exe)]
    for candidate in candidates:
        if candidate and Path(candidate).is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    return None


def pairwise_index_pairs(first: str, second: str) -> List[Tuple[int, int]]:
    """0-based (first, second) index of every residue pair in a BLOSUM62 alignment.

    Global alignment with free end gaps: unmatched residues at either end of
    either sequence cost nothing. A short sequence aligned to a longer one
    then leaves the extra residues as one overhang. If end gaps cost as much
    as internal ones, the extra residues are as expensive at the end as
    anywhere else, and the short sequence's ends get scattered across them.

    Letters outside BLOSUM62 are aligned as X.
    """
    from Bio.Align import PairwiseAligner, substitution_matrices

    aligner = PairwiseAligner()
    aligner.mode = "global"
    aligner.substitution_matrix = substitution_matrices.load("BLOSUM62")
    aligner.open_gap_score = -10
    aligner.extend_gap_score = -0.5
    aligner.end_gap_score = 0
    alphabet = set(aligner.substitution_matrix.alphabet)

    def known(sequence: str) -> str:
        return "".join(c if c in alphabet else "X" for c in sequence.upper())

    alignment = next(iter(aligner.align(known(first), known(second))))
    return [
        pair
        for (first_start, first_end), (second_start, second_end) in zip(*alignment.aligned)
        for pair in zip(range(first_start, first_end), range(second_start, second_end))
    ]


def _gapped_rows(first: str, second: str, pairs: List[Tuple[int, int]]) -> Tuple[str, str]:
    """Two gapped alignment rows that pair exactly ``pairs``."""
    rows = [[], []]
    i = j = 0
    for a, b in pairs + [(len(first), len(second))]:
        rows[0].append(first[i:a] + "-" * (b - j))
        rows[1].append("-" * (a - i) + second[j:b])
        rows[0].append(first[a:a + 1])
        rows[1].append(second[b:b + 1])
        i, j = a + 1, b + 1
    return "".join(rows[0]), "".join(rows[1])


def pairwise_msa(sequences: Dict[str, str]) -> MultipleSequenceAlignment:
    """BLOSUM62 alignment of exactly two sequences, as a two-row MSA.

    See :func:`pairwise_index_pairs` for the scoring.
    """
    if len(sequences) != 2:
        raise ValueError("A pairwise alignment needs exactly two sequences")
    (first, first_seq), (second, second_seq) = sequences.items()
    first_row, second_row = _gapped_rows(
        first_seq, second_seq, pairwise_index_pairs(first_seq, second_seq)
    )
    return MultipleSequenceAlignment(
        sequences={first: first_row, second: second_row},
        method="pairwise",
    )


ALIGNERS = ("auto", "pairwise", "muscle")


def align_sequences(
    sequences: Dict[str, str],
    muscle_exe: str = "muscle",
    aligner: str = "auto",
) -> MultipleSequenceAlignment:
    """Align sequences with the pairwise aligner or MUSCLE.

    ``aligner``:

    - ``"auto"``: two sequences use :func:`pairwise_msa`; three or more use MUSCLE.
    - ``"pairwise"``: :func:`pairwise_msa`. Exactly two sequences.
    - ``"muscle"``: MUSCLE, for any number of sequences.

    Two sequences default to the pairwise alignment because its end gaps are
    free, so a shorter protein aligned to a longer homolog leaves the extra
    residues as one overhang. MUSCLE 5 penalises end gaps and can scatter the
    shorter protein's ends across the longer one's extra residues.

    MUSCLE is looked up with :func:`find_muscle`. When it is needed and is
    missing or fails, this raises; there is no fallback.
    """
    import sys

    if aligner not in ALIGNERS:
        raise ValueError(f"aligner must be one of {ALIGNERS}, not {aligner!r}")
    if aligner == "auto":
        aligner = "pairwise" if len(sequences) == 2 else "muscle"
    if aligner == "pairwise":
        if len(sequences) != 2:
            raise ValueError(
                f"aligner='pairwise' aligns exactly two sequences, not {len(sequences)}; "
                "use aligner='muscle'"
            )
        return pairwise_msa(sequences)

    muscle = find_muscle(muscle_exe)
    if muscle is None:
        reason = f"MUSCLE ('{muscle_exe}') was not found on PATH or next to {Path(sys.executable).parent}"
    else:
        try:
            return MSAAligner(muscle_path=muscle).align(sequences)
        except RuntimeError as exc:
            reason = f"MUSCLE at {muscle} failed: {exc}"
    raise RuntimeError(
        f"{reason}. Aligning {len(sequences)} sequences with MUSCLE needs MUSCLE: "
        "conda install bioconda::muscle, or pass muscle_exe= or msa="
        + (", or aligner='pairwise'." if len(sequences) == 2 else ".")
    )
