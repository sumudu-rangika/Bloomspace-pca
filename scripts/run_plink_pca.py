#!/usr/bin/env python3
"""Run PLINK 2.0 PCA on the merged dataset.

This script merges the transposed genotype matrices (from client 1 and client 2),
converts them into a standard VCF file, and runs PLINK 2.0 PCA for 10 components.
"""

import argparse
import gzip
import subprocess
from pathlib import Path


def convert_transposed_tsv_to_vcf(
    tsv_path_1: Path,
    tsv_path_2: Path,
    output_vcf: Path,
) -> int:
    """Convert two transposed genotype TSV.GZ files to a single gzipped VCF file.

    Parameters
    ----------
    tsv_path_1 : Path
        Path to client 1 transposed TSV (features as rows, samples as columns).
    tsv_path_2 : Path
        Path to client 2 transposed TSV (features as rows, samples as columns).
    output_vcf : Path
        Destination path for output .vcf.gz file.

    Returns
    -------
    int
        Total number of variants written to the VCF file.
    """
    print(f"Reading input matrices:\n  - {tsv_path_1}\n  - {tsv_path_2}")
    output_vcf.parent.mkdir(parents=True, exist_ok=True)

    gt_map = {"0": "0/0", "1": "0/1", "2": "1/1"}

    variant_count = 0
    with gzip.open(tsv_path_1, "rt") as f1, gzip.open(tsv_path_2, "rt") as f2:
        # Read header rows (sample IDs)
        samples_1 = f1.readline().strip().split("\t")
        samples_2 = f2.readline().strip().split("\t")
        all_samples = samples_1 + samples_2
        print(
            f"Combined sample count: {len(all_samples)} ({len(samples_1)} + {len(samples_2)})"
        )

        with gzip.open(output_vcf, "wt", compresslevel=6) as vcf_out:
            # Write standard VCF headers
            vcf_out.write("##fileformat=VCFv4.2\n")
            vcf_out.write("##source=Bloomspace-pca-converter\n")
            vcf_out.write(
                '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">\n'
            )
            vcf_out.write(
                "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t"
                + "\t".join(all_samples)
                + "\n"
            )

            # Stream variant rows
            for line1, line2 in zip(f1, f2):
                parts1 = line1.strip().split("\t")
                parts2 = line2.strip().split("\t")
                var_id = parts1[0]

                # Parse variant identifier (e.g., "1:858952:A:G")
                tokens = var_id.split(":")
                if len(tokens) >= 4:
                    chrom, pos, ref, alt = tokens[0], tokens[1], tokens[2], tokens[3]
                else:
                    chrom, pos, ref, alt = "1", str(variant_count + 1), "A", "G"

                # Convert dosage/counts (0, 1, 2) to VCF genotypes
                gts_1 = [gt_map.get(val, "./.") for val in parts1[1:]]
                gts_2 = [gt_map.get(val, "./.") for val in parts2[1:]]
                all_gts = gts_1 + gts_2

                vcf_out.write(
                    f"{chrom}\t{pos}\t{var_id}\t{ref}\t{alt}\t.\tPASS\t.\tGT\t"
                    + "\t".join(all_gts)
                    + "\n"
                )
                variant_count += 1
                if variant_count % 50000 == 0:
                    print(f"  Processed {variant_count:,} variants...")

    print(f"VCF written successfully: {output_vcf} ({variant_count:,} variants).")
    return variant_count


def run_plink2_pca(
    plink_bin: Path,
    vcf_path: Path,
    output_prefix: Path,
    num_pcs: int = 10,
) -> Path:
    """Execute PLINK 2.0 PCA on the converted VCF file.

    Parameters
    ----------
    plink_bin : Path
        Path to plink2 binary executable.
    vcf_path : Path
        Path to input VCF file (.vcf.gz).
    output_prefix : Path
        Prefix for PLINK 2.0 output files.
    num_pcs : int, optional
        Number of principal components to calculate (default is 10).

    Returns
    -------
    Path
        Path to the generated .eigenvec file.
    """
    if not plink_bin.exists():
        raise FileNotFoundError(f"PLINK 2 binary not found at {plink_bin}")

    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(plink_bin),
        "--vcf",
        str(vcf_path),
        "--pca",
        str(num_pcs),
        "--out",
        str(output_prefix),
    ]

    print(f"Executing PLINK 2.0 PCA command:\n  {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    print(result.stdout)

    eigenvec_file = output_prefix.with_suffix(".eigenvec")
    if not eigenvec_file.exists():
        # PLINK2 produces <prefix>.eigenvec directly
        eigenvec_file = Path(f"{output_prefix}.eigenvec")

    if not eigenvec_file.exists():
        raise FileNotFoundError(
            f"Expected PLINK output {eigenvec_file} was not generated."
        )

    print(f"PLINK PCA completed successfully: {eigenvec_file}")
    return eigenvec_file


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Run PLINK 2.0 PCA on merged datasets."
    )
    parser.add_argument(
        "--file1",
        type=Path,
        default=Path("data/testData_1transposed.tsv.gz"),
        help="Path to partition 1 TSV.GZ dataset.",
    )
    parser.add_argument(
        "--file2",
        type=Path,
        default=Path("data/testData_2transposed.tsv.gz"),
        help="Path to partition 2 TSV.GZ dataset.",
    )
    parser.add_argument(
        "--plink-bin",
        type=Path,
        default=Path("bin/plink2"),
        help="Path to plink2 executable.",
    )
    parser.add_argument(
        "--vcf-out",
        type=Path,
        default=Path("data/plink_run/full_dataset.vcf.gz"),
        help="Path for generated VCF file.",
    )
    parser.add_argument(
        "--plink-out-prefix",
        type=Path,
        default=Path("data/plink_run/plink_pca"),
        help="Prefix for PLINK output files.",
    )
    parser.add_argument(
        "--num-pcs",
        type=int,
        default=10,
        help="Number of principal components to compute.",
    )
    return parser.parse_args()


def main() -> None:
    """Main execution entry point."""
    args = parse_args()

    # Step 1: Convert TSV files to VCF
    convert_transposed_tsv_to_vcf(
        tsv_path_1=args.file1,
        tsv_path_2=args.file2,
        output_vcf=args.vcf_out,
    )

    # Step 2: Run PLINK 2.0 PCA
    run_plink2_pca(
        plink_bin=args.plink_bin,
        vcf_path=args.vcf_out,
        output_prefix=args.plink_out_prefix,
        num_pcs=args.num_pcs,
    )


if __name__ == "__main__":
    main()
