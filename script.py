import numpy as np 
import pandas as pd 
import matplotlib.pyplot as plt

#--------------------------------------------------
#1. Load federated right eigenvectors and scale them by their corresponding singular values
#--------------------------------------------------
n_clients = 4
svals = pd.read_csv( "bloomspace-pca-test.O6h2Mu/plain/client_0/eigenvalue.csv", header=None ).squeeze().to_numpy()

dfs = []
for i in range(n_clients): 
    dfi = pd.read_csv( f"bloomspace-pca-test.O6h2Mu/plain/client_{i}/right_eigenvector.csv", sep="\t", index_col=0 )
    dfi["Cohort"] = f"Client {i}" 
    dfs.append(dfi)
    
#Combine all client eigenvectors
df_fed = pd.concat(dfs, axis=0)

#Calculate the first two federated principal components
df_fed["PC1"] = df_fed["0"] * svals[0] 
df_fed["PC2"] = df_fed["1"] * svals[1]

#--------------------------------------------------
#2. Add cohort labels to centralized PCA results (df_pca must already exist)
#--------------------------------------------------
#cohort_sizes = [len(df) for df in dfs]

#dfpca = dfpca.copy()
#dfpca["Cohort"] = np.repeat( [f"Client {i}" for i in range(nclients)], cohort_sizes )

#--------------------------------------------------
#3. Align SVD signs Eigenvectors can differ by a sign without changing the mathematical solution
#--------------------------------------------------
#for pc in ["PC1", "PC2"]: correlation = np.corrcoef( dfpca[pc].tonumpy(), dffed[pc].tonumpy() )[0, 1]
#if correlation < 0: df_fed[pc] *= -1

#--------------------------------------------------
#4. Plot centralized and federated PCA results
#--------------------------------------------------
#fig, (ax1, ax2) = plt.subplots( 2, 1, figsize=(9, 10) )

fig, ax2 = plt.subplots(figsize=(9, 5))
colors = [ "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728" ]
for i, color in enumerate(colors): 
    cohort = f"Client {i}"
    mask = df_fed["Cohort"] == cohort
    ax2.scatter(
        df_fed.loc[mask, "PC1"],
        df_fed.loc[mask, "PC2"],
        label=cohort,
        color=color,
        alpha=0.75,
        s=50
    )

#maskcentral = dfpca["Cohort"] == cohort
#ax1.scatter( dfpca.loc[maskcentral, "PC1"], dfpca.loc[maskcentral, "PC2"], label=cohort, color=color, alpha=0.75, s=50 )

#Federated PCA
#maskfederated = dffed["Cohort"] == cohort

#ax2.scatter( dffed.loc[maskfederated, "PC1"], dffed.loc[maskfederated, "PC2"], label=cohort, color=color, alpha=0.75, s=50 )

#Centralized PCA formatting
#ax1.settitle("Centralized PCA (Pooled SVD)") ax1.setxlabel("PC 1") ax1.set_ylabel("PC 2") ax1.legend() ax1.grid(True, linestyle="--", alpha=0.5)

#Federated PCA formatting
ax2.set_title("Federated PCA (FedPCA - 4 Clients)") 
ax2.set_xlabel("PC 1") 
ax2.set_ylabel("PC 2") 
ax2.legend() 
ax2.grid(True, linestyle="--", alpha=0.5)

plt.tight_layout() 

# Save the plot
plt.savefig(
    "test3_plain.png",
    dpi=300,
    bbox_inches="tight"
)

# Optional: save as PDF
#plt.savefig(
#    "plots/federated_pca_4_clients_v4.pdf",
#    bbox_inches="tight"
#)

plt.show()
