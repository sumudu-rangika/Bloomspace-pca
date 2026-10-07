import argparse
import pandas as pd
import numpy as np
import sys

def error(msg):
    print(f"❌ {msg}")
    return False

def infer_csv_params(filepath, sep):
    with open(filepath, 'r') as f:
        first_line = f.readline().rstrip('\n')
    
    # 1. Standard pandas to_csv output: empty index name
    if first_line.startswith(sep) or first_line.startswith(f'""{sep}'):
        return {'header': 0, 'index_col': 0}
        
    # 2. Check if the first column and row are strictly numeric
    df_test = pd.read_csv(filepath, sep=sep, header=None, index_col=None, nrows=5)
    
    col0_is_numeric = pd.api.types.is_numeric_dtype(df_test.iloc[:, 0])
    
    row0_is_numeric = True
    for val in df_test.iloc[0].dropna():
        try:
            float(val)
        except (ValueError, TypeError):
            row0_is_numeric = False
            break
            
    return {
        'header': None if row0_is_numeric else 0,
        'index_col': None if col0_is_numeric else 0
    }

def compare_csvs(file1, file2, rtol=1e-3, atol=3e-3, label=None):
    name = label if label else str(file1)
    # Detect separator based on extension or just try tab then comma
    sep = "\t" if str(file1).endswith((".tsv", ".tsv.gz", ".all", ".csv")) else ","
    
    params1 = infer_csv_params(file1, sep)
    params2 = infer_csv_params(file2, sep)
    
    if params1 != params2:
        return error(f"Structure mismatch: {file1} inferred as {params1}, but {file2} inferred as {params2}")
        
    try:
        df1 = pd.read_csv(file1, sep=sep, **params1)
        df2 = pd.read_csv(file2, sep=sep, **params2)
    except Exception as e:
        return error(f"Failed to read files: {e}")

    if df1.shape != df2.shape:
        return error(f"Shape mismatch: {name} ({df1.shape} vs {df2.shape})")

    # Check for floating point equality
    num1 = set(df1.select_dtypes(include=[np.number]).columns)
    num2 = set(df2.select_dtypes(include=[np.number]).columns)
    numeric_cols = [c for c in df1.columns if c in num1.intersection(num2)]

    try:
        pd.testing.assert_frame_equal(df1, df2, check_like=True, rtol=rtol, atol=atol)
        max_err_str = ""
        if numeric_cols:
            diff = np.abs(df1[numeric_cols].to_numpy() - df2[numeric_cols].to_numpy())
            max_err = diff.max()
            if df1.shape[1] == 1:
                rel = (diff / (np.abs(df1[numeric_cols].to_numpy()) + 1e-12)).max()
                max_err_str = f" (max diff: {max_err:.2e}, rel: {rel:.2e})"
            else:
                max_err_str = f" (max diff: {max_err:.2e})"
        print(f"✅ MATCH: {name}{max_err_str}")
        return True
    except AssertionError as e:
        # PCA eigenvectors and projections are unique only up to a sign flip.
        try:
            if numeric_cols:
                pd.testing.assert_frame_equal(df1[numeric_cols].abs(), df2[numeric_cols].abs(), check_like=True, rtol=rtol, atol=atol)
                diff_abs = np.abs(df1[numeric_cols].abs().to_numpy() - df2[numeric_cols].abs().to_numpy())
                max_err = diff_abs.max()
                print(f"✅ MATCH: {name} (sign-flipped | max diff: {max_err:.2e})")
                return True
        except (AssertionError, TypeError) as e_abs:
            diff_abs = np.abs(df1[numeric_cols].abs().to_numpy() - df2[numeric_cols].abs().to_numpy())
            max_err = diff_abs.max()
            error(f"DIFF: {name} (sign-flipped max diff: {max_err:.2e} vs atol={atol})\n   {e_abs}")
            return False
            
        error(f"DIFF: {name}\n   {e}")
        return False

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare two CSV/TSV files with floating point tolerance.")
    parser.add_argument("file1", help="First file path")
    parser.add_argument("file2", help="Second file path")
    parser.add_argument("--label", type=str, default=None, help="Display label for comparison output")
    parser.add_argument("--rtol", type=float, default=1e-3, help="Relative tolerance (default: 1e-3)")
    parser.add_argument("--atol", type=float, default=3e-3, help="Absolute tolerance (default: 3e-3)")
    
    args = parser.parse_args()
    
    if compare_csvs(args.file1, args.file2, args.rtol, args.atol, label=args.label):
        sys.exit(0)
    else:
        sys.exit(1)
