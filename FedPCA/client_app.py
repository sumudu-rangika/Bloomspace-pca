# client_app.py
   
import os 
import warnings
import numpy as np
import hashlib
from flwr.app import Context, Message, MetricRecord, RecordDict, ArrayRecord, ConfigRecord
from flwr.clientapp import ClientApp
from .task import load_dataset
from .FC_Federated_PCA import FCFederatedPCA
#from .COParams import COParams
from .TabData import TabData
from flwr.common import Array
from .SVD import SVD

# Flower ClientApp
app = ClientApp()
pca = FCFederatedPCA()

@app.query()
def query(msg: Message, context: Context):
    """ Client receives the initial message from the Server App; Starting the Client App """

    stage = msg.content["config"]["stage"]
    
    # // Each client load dataset only once
    print(
        f"PID={os.getpid()}, "
        f"partition={context.node_config['partition-id']}, "
        f"pca_id={id(pca)}"
		f"output_dir={pca.output_dir}"
    )

	# Configure client-specific output directory once
    if pca.client_id is None:
        pca.setup_client_output(partition_id)

        print(
            f"Client {partition_id} output directory: "
            f"{pca.output_dir}"
        )
		
    if pca.tabdata is None:
        # Flower's partition ID identifies the simulated node
        partition_id = int(context.node_config["partition-id"])

        print(f"Loading dataset for client {partition_id}")
       
        pca.df, pca.tabdata = load_dataset(partition_id) 
        print("dataset loaded")
        print(f"df shape: {pca.df.shape}")
        print(f"TabData shape: {pca.tabdata.data.shape}")
        
        k = int(msg.content["config"]["k"])
        n_iter = int(msg.content["config"]["n_iter"])

        pca.k = k
        pca.n_iter = n_iter    

    # // Create the SVD object ONCE
    print("..... before SVD init")
    if pca.pca is None:
        pca.pca = SVD(
                H=None,
                G=None,
                S=None,
                tabdata=pca.tabdata,
                k=pca.k,
        )
        print(f"..... SVD initialized for partition_id: {context.node_config['partition-id']}")

    #-------------------------------------------------------
    # // Preprocessing - read input files & collect metadata 
    #-------------------------------------------------------
    if stage == "check_row_names":
        result = pca.read_input_files(pca.tabdata)
        
        sample_count = result["SAMPLE_COUNT"]
        nan_count = result["NAN"]

        metadata = ConfigRecord(
            {
                "feature_hash": hash_feature_index(pca.df),
                "n_features": int(pca.df.shape[0]),
            }
        )

        print(
            f"Client {partition_id}: {pca.df.shape[0]} features, "
            f"feature hash = {metadata['feature_hash']}"
        )

        arrays = ArrayRecord({
            "SAMPLE_COUNT": Array(
                np.asarray(sample_count, dtype=np.int64)
            ),
            "NAN": Array(
                np.asarray(nan_count, dtype=np.int64)
            ),
        })
        
        return Message(
            content=RecordDict({
                "config": ConfigRecord({
                    "stage": stage
                }),
                "arrays": arrays,
                "metadata": metadata,
            }),
            reply_to=msg,
        )

    #----------------------------------------------------------------
    # // Preprocessing - compute mean for each feature across samples 
    #----------------------------------------------------------------
    elif stage == "compute_means":
        local_sums = pca.compute_sums()
	
        arrays = ArrayRecord({
            "local_sums": Array(np.asarray(local_sums, dtype=np.float64)),
            #"col_count": Array(np.asarray(col_count, dtype=np.float64)),
        })

        return Message(
            content=RecordDict({
                "config": ConfigRecord({
                    "stage": stage
                }),
                "arrays": arrays,
            }),
            reply_to=msg,
        )
    
    #-----------------------------------------------------------------------
    # // Preprocessing - compute sum of sqrs for each feature across samples
    #-----------------------------------------------------------------------
    elif stage == "compute_std":
        global_mean = msg.content["arrays"]["GLOBAL_MEAN"].numpy()
        result = pca.compute_sum_of_squares(global_mean)

        sum_of_sqrs = result["SUM_OF_SQUARES"]        
        arrays = ArrayRecord({
            "sum_of_sqrs": Array(np.asarray(sum_of_sqrs, dtype=np.float64)),
        })

        return Message(
            content=RecordDict({
                "config": ConfigRecord({
                    "stage": stage
                }),
                "arrays": arrays,
            }),
            reply_to=msg,
        )
    
    #-------------------------------------------------------------------------------------------------------------------
    # // Preprocessing - perform centering, mean imputation, scaling, select highly variable features to standadise data
    #-------------------------------------------------------------------------------------------------------------------
    elif stage == "apply_scaling":
        incoming = msg.content["arrays"]

        std = incoming["STDS"].numpy().astype(np.float64)
        variances = incoming["VARIANCES"].numpy().astype(np.float64)
        select = incoming["SELECT"].numpy().astype(np.int64)
        remove = incoming["REMOVE"].numpy().astype(np.int64)

        incoming_data = {
            "STDS": std,
            "VARIANCES": variances,
            "SELECT": select,
            "REMOVE": remove,
        }

        result = pca.apply_scaling(incoming_data, highly_variable=True)
        print("Scaled data shape:", pca.tabdata.scaled.shape)

        arrays = ArrayRecord({
            "tabdata_scaled_shape": Array(np.asarray(result, dtype=np.float64)),
        })

        return Message(
            content=RecordDict({
                "config": ConfigRecord({
                    "stage": stage
                }),
                "arrays": arrays,
            }),
            reply_to=msg,
        )

    #--------------------------
    # // Start power iterations
    #--------------------------
    # // All clients receive the same initial randon H from server 
    # // Client first update the local G; and then iteratively update the local H
    elif stage == "iter":
        H_global = msg.content["arrays"]["H_GLOBAL"].numpy()
        print("msg: received H_GLOBAL", H_global.shape)

        result = pca.update_h(H_global, stage)

        arrays = ArrayRecord({
            "H_LOCAL": Array(np.asarray(result, dtype=np.float64))
        })

        return Message(
            content=RecordDict({
                "config": ConfigRecord({
                    "stage": stage
                }),
                "arrays": arrays,
            }),
            reply_to=msg,
        )

    #----------------------
    # // Reduced covariance
    #----------------------
    elif stage == "reduced":
        H_global = msg.content["arrays"]["H_GLOBAL"].numpy()
        print("msg: received final H_GLOBAL", H_global.shape)

        result = pca.update_h(H_global, stage)

        arrays = ArrayRecord({
            "REDUCED_COV": Array(np.asarray(result, dtype=np.float64))
        })

        return Message(
            content=RecordDict({
                "config": ConfigRecord({
                    "stage": stage
                }),
                "arrays": arrays,
            }),
            reply_to=msg,
        )

    #--------------------------------------------------------------------------------
    # // Compute local g and compute local eigenvector norm (start of Gram Algorithm)
    #--------------------------------------------------------------------------------
    elif stage == "compute_final_h":
        u_global = msg.content["arrays"]["U_GLOBAL"].numpy()
        current_vector = msg.content["config"]["CURRENT_VECTOR"]
        print("received U_GLOBAL", u_global.shape)

        pca_G = pca.project_u(u_global)
        local_eigenvector_norm = pca.compute_local_eigenvector_norm(current_vector)

        arrays = ArrayRecord({
            "LOCAL_EIGENVECTOR_NORM": Array(np.asarray(local_eigenvector_norm["LOCAL_EIGENVECTOR_NORM"], dtype=np.float64))
        })
        print("compute_final_h/project_u() stage finished") 
        
        return Message(
            content=RecordDict({
                "config": ConfigRecord({
                    "stage": stage
                }),
                "arrays": arrays,
            }),
            reply_to=msg,
        )
    
    #------------------------
    # // compute local conorm
    #------------------------ 
    elif stage == "compute_local_conorm":
        global_eigenvector_norm = msg.content["arrays"]["GLOBAL_EIGENVECTOR_NORM"].numpy()
        #orthonormalisation_done = (msg.content["config"]["ORTHONORMALISATION_DONE"])
        current_vector = (msg.content["config"]["CURRENT_VECTOR"])
        print("STEP 8: received GLOBAL_EIGENVECTOR_NORM")

        local_conorms = pca.calculate_local_vector_conorms(global_eigenvector_norm, current_vector)
        
        arrays = ArrayRecord({
            "LOCAL_CONORMS": Array(np.asarray(local_conorms["LOCAL_CONORMS"], dtype=np.float64))
        })
        print("STEP 9: compute local_conorms finished")

        return Message(
            content=RecordDict({
                "config": ConfigRecord({
                    "stage": stage
                }),
                "arrays": arrays,
            }),
            reply_to=msg,
        )
    
    #----------------------
    # // compute local norm
    #----------------------
    elif stage == "compute_local_norm":
        global_conorms = msg.content["arrays"]["GLOBAL_CONORMS"].numpy()
        current_vector = (msg.content["config"]["CURRENT_VECTOR"])
        print("STEP 10: received GLOBAL_CONORMS")
        
        pca.orthogonalise_current(global_conorms, current_vector)
        
        local_eigenvector_norm = pca.compute_local_eigenvector_norm(current_vector)
        #local_eigenvector_norm = result["LOCAL_EIGENVECTOR_NORM"]
        #orthonormalisation_done = result["ORTHONORMALISATION_DONE"]        
 
        #arrays = ArrayRecord({
        #    "LOCAL_ORTHOGONALISE": Array(np.asarray(local_eigenvector_norm, dtype=np.float64)),
        #    "ORTHONORMALISATION_DONE": Array(np.asarray(orthonormalisation_done, dtype=np.bool_))
        #})        

        arrays = ArrayRecord({
            "LOCAL_ORTHOGONALISE": Array(np.asarray(local_eigenvector_norm["LOCAL_EIGENVECTOR_NORM"], dtype=np.float64))
        })
        #print("STEP 9: compute  finished")
    
        return Message(
            content=RecordDict({
                "config": ConfigRecord({
                    "stage": stage
                }),
                "arrays": arrays,
            }),
            reply_to=msg,
        )

    #------------
    # // update h
    #------------
    elif stage == "normalise_g_upgate_h":
        global_eigenvector_norm = msg.content["arrays"]["GLOBAL_EIGENVECTOR_NORM"].numpy()
        pca.normalise_orthogonalised_matrix(global_eigenvector_norm)
        h_local = pca.send_h()

        arrays = ArrayRecord({
            "H_LOCAL": Array(np.asarray(h_local["H_LOCAL"], dtype=np.float64))
        })

        return Message(
            content=RecordDict({
                "config": ConfigRecord({
                    "stage": stage
                }),
                "arrays": arrays,
            }),
            reply_to=msg,
        )
    
    #-----------------------
    # // compute projections
    #----------------------- 
    elif stage == "get_h_and_compute_projections":
        global_H_matrix = msg.content["arrays"]["H_GLOBAL"].numpy()
        pca.save_h(global_H_matrix)
        projections = pca.compute_projections()

        arrays = ArrayRecord({
            "PROJECTIONS": Array(np.asarray(projections, dtype=np.float64))
        })
        
        return Message(
            content=RecordDict({
                "config": ConfigRecord({
                    "stage": stage
                }),
                "arrays": arrays,
            }),
            reply_to=msg,
        )

    #---------------------
    # // share projections 
    #---------------------
    elif stage == "share_projections":
        final = msg.content["arrays"]["PROJECTIONS"].numpy()

        #save local projections
        pca.save_projections(final)

        #save global projections
        #pca.pca.projections = final
        #pca.pca.save_projections(
        #pca.projection_file + ".all",
        #sep=str(pca.output_delimiter)
        #)

        #save remaining pca results
        #pca.save_explained_variance()
        pca.save_pca()
        pca.save_scaled_data()
        pca.save_logs()
        pca.copy_input_to_output()

        #tell server that this client finished
        return Message(
                content=RecordDict({
                    "metrics": MetricRecord({
                        "FINISHED": 1.0,
                    })
                }),
                reply_to=msg,
        )


    else:
        raise ValueError(f"Unknown stage {stage}")

#    return Message(
#            content=RecordDict({
#                "config": ConfigRecord({
#                    "stage": stage
#                }),
#                #"arrays": ArrayRecord({
#                #    "H_LOCAL": Array(H_local)
#                "arrays": arrays,

#            }),
#            reply_to=msg

#    )


def hash_feature_index(df) -> str:
    """Hash feature IDs and their order without sending the IDs to the server."""
    digest = hashlib.sha256()
    for feature_id in df.index:
        digest.update(str(feature_id).encode("utf-8"))
        digest.update(b"\0")
    return digest.hexdigest()

