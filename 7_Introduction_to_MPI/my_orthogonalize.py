from mpi4py import MPI
import numpy as np

def make_test_vectors(comm):
    rank = comm.Get_rank()
    rng = np.random.default_rng(seed=100 + rank)   # random generator for each rank

    # Each rank chooses its own local size (between 50 and 200)
    n_local = int(rng.integers(50, 200))

    # Find global starting offset using Exscan (no rank knows others' sizes)
    my_n   = np.array([n_local], dtype=np.int64)    # local size of each rank generated
    offset = np.zeros(1, dtype=np.int64)      # offset of each rank
    comm.Exscan(my_n, offset, op=MPI.SUM)    # sum of all previous ranks sizes
    if rank == 0:
        offset[0] = 0   # because no ranks before to sum up

    # Create 4 non-orthogonal vectors using global positions
    x = np.arange(offset[0], offset[0] + n_local, dtype=np.float64)   
    v1 = np.ones(n_local, dtype=np.float64)
    v2 = 0.5 * v1 + np.sin(0.1 * x)
    v3 = 0.3 * v1 - 0.6 * v2 + np.cos(0.2 * x)
    v4 = 0.2 * v1 + np.cos(0.05 * x)   # same style as previous vectors
    return v1, v2, v3, v4   

def dist_dot(comm, u_loc, v_loc):      # dot product of two vectors
    """Computes global dot product <u, v> across all ranks."""
    local_sum  = np.array([np.dot(u_loc, v_loc)], dtype=np.float64)    # local dot product
    global_sum = np.zeros(1, dtype=np.float64)     # empty array for results
    comm.Allreduce(local_sum, global_sum, op=MPI.SUM)     # add up all the local dot products
    return float(global_sum[0])

def dist_norm(comm, u_loc):
    """Computes global vector length ||u||_2 across all ranks."""
    return float(np.sqrt(dist_dot(comm, u_loc, u_loc)))

def orthonormalize_four(comm, v1, v2, v3, v4):   # includes v4
    # Make copies so we don't overwrite the original input vectors
    w1, w2, w3, w4 = v1.copy(), v2.copy(), v3.copy(), v4.copy()    # original stay the same   

    # Step 1: Normalize w1 -> q1
    q1 = w1 / dist_norm(comm, w1)

    # Step 2: Subtract q1's shadow from w2, w3 and w4 (batched into 1 Allreduce!)
    local_p  = np.array([np.dot(q1, w2), np.dot(q1, w3), np.dot(q1, w4)], dtype=np.float64)   
    global_p = np.zeros(3, dtype=np.float64)   
    comm.Allreduce(local_p, global_p, op=MPI.SUM)
    w2 -= global_p[0] * q1
    w3 -= global_p[1] * q1
    w4 -= global_p[2] * q1   

    # Step 3: Normalize w2 -> q2
    q2 = w2 / dist_norm(comm, w2)

    # Step 4: Subtract q2's shadow from w3 and w4 (batched into 1 Allreduce!)
    local_p  = np.array([np.dot(q2, w3), np.dot(q2, w4)], dtype=np.float64)   
    global_p = np.zeros(2, dtype=np.float64)   
    comm.Allreduce(local_p, global_p, op=MPI.SUM)   
    w3 -= global_p[0] * q2  
    w4 -= global_p[1] * q2   

    # Step 5: Normalize w3 -> q3
    q3 = w3 / dist_norm(comm, w3)

    # Step 6: Subtract q3's shadow from w4
    w4 -= dist_dot(comm, q3, w4) * q3   

    # Step 7: Normalize w4 -> q4
    q4 = w4 / dist_norm(comm, w4)   

    return q1, q2, q3, q4   

def check_basis(comm, q1, q2, q3, q4):   # check if its orthonormal
    rank = comm.Get_rank()

    # Lengths should all be 1.0
    n1, n2, n3, n4 = dist_norm(comm, q1), dist_norm(comm, q2), dist_norm(comm, q3), dist_norm(comm, q4)   

    # Pairwise dot products should all be ~0.0
    d12 = dist_dot(comm, q1, q2)
    d13 = dist_dot(comm, q1, q3)
    d14 = dist_dot(comm, q1, q4)   
    d23 = dist_dot(comm, q2, q3)
    d24 = dist_dot(comm, q2, q4)   
    d34 = dist_dot(comm, q3, q4)   

    if rank == 0:
        print(f"Norms (want 1.0):   {n1:.6f}, {n2:.6f}, {n3:.6f}, {n4:.6f}")   
        print(f"Dots  (want 0.0):   {d12:.2e}, {d13:.2e}, {d14:.2e}, {d23:.2e}, {d24:.2e}, {d34:.2e}")   

def gather_uneven(comm, local_vec):
    rank, size = comm.Get_rank(), comm.Get_size()

    # 1. Rank 0 collects every rank's local length
    my_n   = np.array([len(local_vec)], dtype=np.int64)
    counts = np.empty(size, dtype=np.int64) if rank == 0 else None
    comm.Gather(my_n, counts, root=0)

    # 2. Rank 0 computes starting positions (displs) and total length N
    if rank == 0:
        displs = np.zeros(size, dtype=np.int64)
        displs[1:] = np.cumsum(counts[:-1])
        full_vec = np.empty(np.sum(counts), dtype=np.float64)
        recv_box = [full_vec, counts, displs, MPI.DOUBLE]
    else:
        full_vec, recv_box = None, None

    # 3. Gather all uneven slices into full_vec on Rank 0!
    comm.Gatherv(local_vec, recv_box, root=0)
    return full_vec

def main():
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()

    # 1. Generate 4 vectors with unknown local sizes
    v1, v2, v3, v4 = make_test_vectors(comm)   

    # 2. Orthogonalize them in parallel
    q1, q2, q3, q4 = orthonormalize_four(comm, v1, v2, v3, v4)   

    # 3. Verify lengths = 1 and dot products = 0
    check_basis(comm, q1, q2, q3, q4)   

    # 4. Optional: reconstruct full q1 on Rank 0 and print total length
    q1_full = gather_uneven(comm, q1)
    if rank == 0:
        print(f"Successfully built orthonormal basis of global length N = {len(q1_full)}!")

if __name__ == "__main__":
    main()