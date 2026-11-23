import os
import os.path as op
from .TabData import TabData
import pandas as pd
import traceback
import numpy as np
from .algo_params import QR
from .SVD import SVD
from .params import INPUT_DIR, OUTPUT_DIR
#from .COParams import COParams
import time
import scipy.linalg as la
from . import shared_functions as sh
import shutil
from scipy.sparse import linalg as lsa
from .utils import get_svds_seed, data_print

class FCFederatedPCA:
    def __init__(self, k=None, n_iter=None, log_transform=True):
        self.step = 0
        self.tabdata = None
        self.df = None
        self.pca = None
        self.log_transform = log_transform
        self.config_available = False
        self.out = None
        self.send_data = False
        self.computation_done = False
        self.coordinator = False
        self.step_queue = [] # this is the initial step queue
        self.state = 'waiting_for_start' # this is the inital state
        self.iteration_counter = 0
        self.converged = False
        self.outliers = []
        self.approximate_pca = True
        self.data_incoming = {}
        self.progress = 0.0
        self.silent_step=False
        self.use_smpc = False
        self.start_time = time.monotonic()
        self.n_iter = n_iter
        self.k = k

        self.means = None
        self.std = None
        self.center = True
        self.unit_variance = True

        self.client_id = None
        self.output_dir = None
        
        self.all_global_eigenvector_norms = []

        #self.input_dir = "input_dir"
        #os.makedirs(self.input_dir, exist_ok=True)
        #self.output_dir = "/Users/sumudusamarasinghe/Documents/Flwr_FedPCA/FedPCA4/FedPCA/output_dir"
        #os.makedirs(self.output_dir, exist_ok=True)

        #self.projection_file = os.path.join(self.output_dir, "projections.csv")
        #self.left_eigenvector_file = os.path.join(self.output_dir, "left_eigenvector.csv")
        #self.right_eigenvector_file = os.path.join(self.output_dir, "right_eigenvector.csv")
        #self.eigenvalue_file = os.path.join(self.output_dir, "eigenvalue.csv")
        #self.scaled_data_file = os.path.join(self.output_dir, "scaled_data.csv")
        #self.log_file = os.path.join(self.output_dir, "run.log")
        #self.explained_variance_file = os.path.join(self.output_dir, "explained_variance_file.csv")
        #self.means_file = os.path.join(self.output_dir, "means_file.csv")
        #self.stds_file = os.path.join(self.output_dir, "stds_file.csv")

        self.output_delimiter = "\t"

    def setup_client_output(self, client_id, base_output_dir: str):
         self.client_id = str(client_id)

         self.output_dir = os.path.join(base_output_dir, f"client_{self.client_id}")

         os.makedirs(self.output_dir, exist_ok=True)

         self.projection_file = os.path.join(self.output_dir, "projections.csv")
         self.left_eigenvector_file = os.path.join(self.output_dir, "left_eigenvector.csv")
         self.right_eigenvector_file = os.path.join(self.output_dir, "right_eigenvector.csv")
         self.eigenvalue_file = os.path.join(self.output_dir, "eigenvalue.csv")
         self.scaled_data_file = os.path.join(self.output_dir, "scaled_data.csv")
         self.log_file = os.path.join(self.output_dir, "run.log")
         self.explained_variance_file = os.path.join(self.output_dir, "explained_variance_file.csv")
         self.means_file = os.path.join(self.output_dir, "means_file.csv")
         self.stds_file = os.path.join(self.output_dir, "stds_file.csv") 

#    def copy_configuration(self, config):
#        print('[STARTUP] Copy configuration and create dir')
#        self.config_available = config.config_available
#        self.input_file = op.join(INPUT_DIR,config.input_dir, config.input_file)
#        os.makedirs(op.join(OUTPUT_DIR,config.output_dir), exist_ok=True)
#        self.left_eigenvector_file = op.join(OUTPUT_DIR,config.output_dir,  config.left_eigenvector_file)
#        self.right_eigenvector_file = op.join(OUTPUT_DIR,config.output_dir, config.right_eigenvector_file)
#        self.eigenvalue_file = op.join(OUTPUT_DIR,config.output_dir, config.eigenvalue_file)
#        self.projection_file = op.join(OUTPUT_DIR,config.output_dir, config.projection_file)
#        self.scaled_data_file =  op.join(OUTPUT_DIR,config.output_dir, config.scaled_data_file)
#        self.explained_variance_file = op.join(OUTPUT_DIR,config.output_dir, config.explained_variance_file)
#        self.means_file = op.join(OUTPUT_DIR,config.output_dir, 'mean.tsv')
#        self.stds_file = op.join(OUTPUT_DIR,config.output_dir, 'std.tsv')
#        self.log_file = op.join(OUTPUT_DIR,config.output_dir, 'run_log.txt')
#        self.output_delimiter = config.output_delimiter
#        self.k = config.k
#        self.exponent = config.exponent

#        self.sep = config.sep
#        self.has_rownames = config.has_rownames
#        self.has_colnames = config.has_colnames
#        self.send_projections = config.send_projections
#        self.subsample = config.subsample

#        self.center = config.center
#        self.unit_variance = config.unit_variance
#        self.highly_variable = config.highly_variable
#        self.perc_highly_var = config.perc_highly_var
#        self.log_transform = config.log_transform
#        self.max_nan_fraction = config.max_nan_fraction


    def read_input_files(self, tabdata):
        self.progress = 0.1
        self.tabdata = tabdata 
        #self.tabdata = TabData.from_file(self.input_file, header=self.has_colnames,
        #                                 index=self.has_rownames, sep=self.sep)

        self.tabdata.scaled = np.asarray(self.tabdata.scaled, dtype=np.float64).copy()
        self.tabdata.scaled[~np.isfinite(self.tabdata.scaled)] = np.nan
        if self.log_transform:
            finite = np.isfinite(self.tabdata.scaled)
            if np.any(self.tabdata.scaled[finite] <= -1.0):
                raise ValueError("log-transform requires finite input values greater than -1")
            print("Log Transform performed")
            self.tabdata.scaled = np.log2(self.tabdata.scaled + 1)
       
        nans = np.sum(np.isnan(self.tabdata.scaled), axis=1)
        infs = np.sum(np.isinf(self.tabdata.scaled), axis=1)
        isneginf = np.sum(np.isneginf(self.tabdata.scaled), axis=1)
        nans = np.sum([nans, isneginf, infs], axis=0)
        self.out = {"ROW_NAMES" : self.tabdata.rows, "SAMPLE_COUNT": self.tabdata.col_count, "NAN": nans}
        return self.out
    
    def set_data(self, df):
        self.tabdata = df

    def init_random(self):
        print('[STARTUP] Random initialisation')
        self.progress = 0.2
        self.pca = SVD.init_random(self.tabdata, k=self.k)
        self.k = self.pca.k
        #return True
        return self.pca.H

    def compute_covariance(self):
        print('[STARTUP] Computing covariance matrix')
        self.init_random()
        self.progress = 0.2
        self.covariance = np.dot(self.tabdata.scaled, self.tabdata.scaled.T)
        print('TABDATA SCALED')
        data_print(self.tabdata.scaled)
        self.k = self.pca.k
        self.out = {COParams.REDCOV.n: self.covariance}


    def set_parameters(self, incoming):
        print('[API] Setting parameters')
        self.k2 = incoming[COParams.PCS.n]*2
        self.k = incoming[COParams.PCS.n]


    def select_rows(self, incoming):
        subset = incoming[COParams.ROW_NAMES.n]
        data_print(subset)
        d = {k: v for v, k in enumerate(self.tabdata.rows)}
        index = []
        for elem in subset:
            if elem in d:
                index.append(d[elem])
        print('INDEX')
        data_print(index)
        self.tabdata.scaled = self.tabdata.scaled[index,:]
        self.tabdata.rows = self.tabdata.rows[index]
        self.tabdata.row_count = len(self.tabdata.rows)


    def compute_sums(self):
        finite = np.isfinite(self.tabdata.scaled)
        self.sums = np.sum(
            np.where(finite, self.tabdata.scaled, 0.0),
            axis=1,
            dtype=np.float64,
        )
        self.valid_counts = np.sum(finite, axis=1, dtype=np.int64)
        self.out = {
            "LOCAL_SUMS": self.sums,
            "VALID_COUNTS": self.valid_counts,
        }
        return self.out

    def compute_sum_of_squares(self, global_mean):
        print("global_mean shape:", global_mean.shape)
        print("global_mean size:", global_mean.size)
        print("global_mean ndim:", global_mean.ndim)
        
        #self.means = global_mean.reshape((-1, 1))
        self.means = global_mean.reshape((len(global_mean),1))
        print(self.means.shape)
        centered = self.tabdata.scaled - self.means
        centered[~np.isfinite(centered)] = 0.0
        self.sos = np.einsum(
            "ij,ij->i",
            centered,
            centered,
            dtype=np.float64,
        )
        self.out = {"SUM_OF_SQUARES": self.sos.flatten()}
        return self.out

    def apply_scaling(self, incoming, highly_variable=True):
        self.std = incoming["STDS"].reshape((len(incoming["STDS"]),1))
        self.variances = incoming["VARIANCES"]
        remove = incoming["REMOVE"] # remove due to 0
        select = incoming["SELECT"] # select due to highly var
        select = np.asarray(select, dtype=np.int64)
        remove = np.asarray(remove, dtype=np.int64)

        if select.size == 0:
            raise ValueError("No variable features remain after preprocessing")
        if np.intersect1d(select, remove).size:
            raise ValueError("Selected features include zero-variance features")

        # Subset before division so zero-variance features are never divided by zero.
        scaled = self.tabdata.scaled[select, :]
        means = self.means[select, :]
        std = self.std[select, :]

        if not np.all(np.isfinite(std)) or np.any(std <= 0.0):
            raise ValueError("Selected features contain invalid standard deviations")

        if self.center:
            scaled = scaled - means
        if self.unit_variance:
            scaled = scaled / std

        if self.center:
            # Missing values become zero after centering: global-mean imputation.
            scaled = np.nan_to_num(scaled, nan=0.0, posinf=0.0, neginf=0.0)
        else:
            scaled = np.where(np.isnan(scaled), means, scaled)

        self.tabdata.scaled = scaled
        self.tabdata.rows = self.tabdata.rows[select]
        self.tabdata.row_count = int(select.size)
        self.means = means
        self.std = std
        self.variances = np.asarray(self.variances)[select]
        print(
            f"Retained {select.size} variable features; "
            f"removed {remove.size} invalid/constant features"
        )
        return np.asarray(self.tabdata.scaled.shape, dtype=np.int64)


    def update_h(self, H_global, stage):
        #print("DEBUG self.pca:", self.pca)
        #print("DEBUG H_global shape:", H_global.shape)
        self.iteration_counter = self.iteration_counter + 1
        
        # First, update the local G estimate
        #self.pca.H = incoming[COParams.H_GLOBAL.n]
        self.pca.H = H_global
        self.pca.G = np.dot(self.tabdata.scaled.T, self.pca.H)
        self.pca.S = np.linalg.norm(self.pca.G, axis=1) #calculate norms

        if 2 <= self.iteration_counter <= self.n_iter+1:
            self.pca.H_list.append(H_global)
        if stage == "iter":
            H_local = np.dot(self.tabdata.scaled, self.pca.G)
            self.pca.H = H_local 
            return H_local
        elif stage == "reduced":
            print("MY H_LIST SIZE:..........", len(self.pca.H_list)) 
            self.init_reduced()
            return self.pca.reduced_covariance 
        else:
            raise ValueError(f"Unknown stage: {stage}")

    def save_scaled_data(self):
        saveme = pd.DataFrame(self.tabdata.scaled)
        saveme.to_csv(self.scaled_data_file, header=False, index=False, sep=str(self.output_delimiter))
        self.computation_done = True
        self.send_data = False
        return True

    def save_pca(self):
        # update PCA and save
        self.save_logs()
        if self.means is not None:
            pd.DataFrame(self.means).to_csv(self.means_file, sep=str(self.output_delimiter))
            pd.DataFrame(self.std).to_csv(self.stds_file, sep=str(self.output_delimiter))
        self.pca.to_csv(self.left_eigenvector_file, self.right_eigenvector_file, self.eigenvalue_file, sep=self.output_delimiter)

    def save_logs(self):
        with open(self.log_file, 'w') as handle:
            handle.write('iterations:\t'+str(self.iteration_counter)+'\n')
            handle.write('runtime:\t' + str(time.monotonic()-self.start_time)+'\n')
        self.out = {"FINISHED": True}

    def orthogonalise_current(self, global_conorms, current_vector):
        """Remove projections onto the already-normalized global columns."""
        if self.pca.G is None:
            raise RuntimeError("G has not been initialized")

        current_vector = int(current_vector)
        conorms = np.asarray(global_conorms, dtype=np.float64).reshape(-1)
        expected = current_vector
        if conorms.size != expected:
            raise ValueError(
                f"Expected {expected} Gram-Schmidt coefficients for column "
                f"{current_vector}, received {conorms.size}"
            )

        if current_vector > 0:
            self.pca.G[:, current_vector] -= (
                self.pca.G[:, :current_vector] @ conorms
            )

    def normalise_current_vector(self, global_eigenvector_norm, current_vector):
        """Normalize one distributed column using its aggregated L2 norm."""
        if self.pca.G is None:
            raise RuntimeError("G has not been initialized")

        current_vector = int(current_vector)
        norm = float(np.asarray(global_eigenvector_norm).reshape(-1)[0])
        if not np.isfinite(norm) or norm <= np.finfo(np.float64).eps:
            raise ValueError(
                f"Cannot normalize G column {current_vector}: norm={norm}"
            )

        self.pca.G[:, current_vector] /= norm

    def finalise_orthonormalised_matrix(self, singular_values):
        """Store exactly one singular-value estimate for each normalized column."""
        values = np.asarray(singular_values, dtype=np.float64).reshape(-1)
        if self.pca.G is None:
            raise RuntimeError("G has not been initialized")
        if values.size != self.pca.G.shape[1]:
            raise ValueError(
                f"Expected {self.pca.G.shape[1]} singular values, "
                f"received {values.size}"
            )
        if not np.all(np.isfinite(values)) or np.any(values <= 0.0):
            raise ValueError("Singular values must be finite and positive")

        self.pca.S = values
        self.all_global_eigenvector_norms = []
        self.orthonormalisation_done = True
        self.computation_done = True
        self.send_data = False

    def compute_projections(self):
        self.pca.projections = np.dot(self.tabdata.scaled, self.pca.G)
        print(self.pca.projections.shape)
        #if self.subsample:
        #    cov = np.cov(self.pca.projections.T)
        #    print(cov.shape)
        #    mean = np.nanmean(self.pca.projections, axis=0)
        #    print(mean.shape)
        #    fake_data = np.random.multivariate_normal(mean = mean, cov = cov, size=self.pca.projections.shape[0])
        #   print(fake_data.shape)
        #   self.out = {COParams.PROJECTIONS.n: fake_data}
        #else:
        #    self.out = {COParams.PROJECTIONS.n: self.pca.projections}

        print("scaled:", self.tabdata.scaled.shape)
        print("G:", self.pca.G.shape)
        print("projection:", self.pca.projections.shape)
        return self.pca.projections
    

    def save_projections(self, incoming=None):
        # Save local clear text projections
        self.pca.save_projections(self.projection_file, sep=str(self.output_delimiter))
        # save global sampled projections

        if incoming is not None:
            #self.pca.projections = incoming[COParams.PROJECTIONS.n]
            self.pca.projections = incoming
            self.pca.save_projections(self.projection_file+'.all', sep=str(self.output_delimiter))

    def save_explained_variance(self):
        varex = sh.variance_explained(eigenvalues=self.pca.S, variances=self.variances)
        pd.DataFrame(varex).to_csv(self.explained_variance_file, sep=str(self.output_delimiter))

    def init_federated_qr(self):
        self.orthonormalisation_done = False
        self.current_vector = 0
        self.global_cornoms = []
        self.local_vector_conorms = []
        self.local_eigenvector_norm = -1
        self.all_global_eigenvector_norms = []

    def init_power_iteration(self):
        self.iteration_counter = 0
        self.converged = False
        self.pca.H = np.dot(self.tabdata.scaled, self.pca.G)
        self.out = {COParams.H_LOCAL.n: self.pca.H}
        self.init_federated_qr()


    def calculate_local_vector_conorms(self, current_vector):
        """Return this client's contributions to Q.T @ g_current."""
        if self.pca.G is None:
            raise RuntimeError("G has not been initialized")

        current_vector = int(current_vector)
        if current_vector <= 0 or current_vector >= self.pca.G.shape[1]:
            raise ValueError(
                f"Current vector must be in [1, {self.pca.G.shape[1] - 1}], "
                f"received {current_vector}"
            )

        local_conorms = (
            self.pca.G[:, :current_vector].T
            @ self.pca.G[:, current_vector]
        ).astype(np.float64, copy=False)
        self.local_vector_conorms = local_conorms
        self.out = {"LOCAL_CONORMS": local_conorms}
        return self.out

    def compute_local_eigenvector_norm(self, current_vector):
        """Return this client's contribution to the squared global norm."""
        if self.pca.G is None:
            raise RuntimeError("G has not been initialized")

        current_vector = int(current_vector)
        self.local_eigenvector_norm = float(
            np.dot(
                self.pca.G[:, current_vector],
                self.pca.G[:, current_vector],
            )
        )
        self.out = {
            "LOCAL_EIGENVECTOR_NORM": np.asarray(
                [self.local_eigenvector_norm],
                dtype=np.float64,
            )
        }
        return self.out
        
    def init_reduced(self):
        H_stack = np.concatenate(self.pca.H_list, axis=1)
        tempo_k = (H_stack.shape[1] - 1)
        H, S, G = lsa.svds(H_stack, k=tempo_k, rng=get_svds_seed())
        H = np.flip(H, axis=1).T
        self.pca.reduced = np.dot(H, self.tabdata.scaled)
        self.pca.reduced_covariance = np.dot(self.pca.reduced, self.pca.reduced.T)
        print("tempo_k:", tempo_k)
        print("H_stack.shape:", H_stack.shape[1])
        print("Length:", len(self.pca.H_list))
        print("tabdata scaled:", self.tabdata.scaled.shape)
        print("reduced:", self.pca.reduced.shape)
        print("tabdata.T:", self.pca.reduced.T.shape)
        print("red cov:", self.pca.reduced_covariance.shape)
        print("H:", H.shape)
        print("reduced.T:", self.pca.reduced.T.shape)
        return self.pca.reduced_covariance        
        
    def project_u(self, u_global):
        self.pca.G = np.dot(self.pca.reduced.T, u_global)
        self.pca.H = np.dot(self.pca.G.T, self.tabdata.scaled.T).T
        print(self.pca.G.shape)
        print(self.pca.H.shape)
        #self.out = {"H_LOCAL": self.pca.H}
        return self.pca.G
    
    def compute_g(self, u_global):
        self.k = min(self.k, u_global.shape[1])
        self.pca.H = u_global[:, 0:self.k]
        #self.pca.G = np.dot(self.tabdata.scaled.T, self.pca.H)[:, 0:self.k]
        self.pca.G = np.dot(self.pca.reduced.T, self.pca.H)[:, 0:self.k]
        print("DIM:",self.pca.G.shape)
        return self.pca.G
        
    def project_u_cov(self, incoming):
        self.pca.H = incoming[COParams.U.n]
        print('Setting k')
        self.k = self.pca.H.shape[1]
        self.pca.G = np.dot(self.tabdata.scaled.T, self.pca.H)

    def save_h(self, global_H_matrix):
        self.pca.H = global_H_matrix

    def send_h(self):
        self.pca.H = np.dot(self.tabdata.scaled, self.pca.G)
        self.out = {"H_LOCAL": self.pca.H}
        return self.out

    #def copy_input_to_output(self):
    #    print('MOVE INPUT TO OUTPUT')
    #    #shutil.copytree(INPUT_DIR, OUTPUT_DIR, dirs_exist_ok=True)
    #    shutil.copytree(self.input_dir, self.output_dir, dirs_exist_ok=True)
