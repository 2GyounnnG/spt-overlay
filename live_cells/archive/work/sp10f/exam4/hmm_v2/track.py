import ctypes
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np
from scipy import spatial

from common import BLOCK, GATES, HERE, LENGTH, SEED, SHM, measured, name_for
from frames import CHUNK, augmented, get_model, noise_images, recipes

sys.path.append(str(Path(__file__).resolve().parents[2] / "mukb"))
from images import locate, LAGS, N


EDGES = np.stack([gate**2 * np.linspace(0,1,N+1)**2 for gate in GATES])
MODES = ("sparse","dense","add_sparse","add_dense","points_sparse","points_dense")
HMM_EDGES = np.stack([np.linspace(0,gate**2,101) for gate in GATES])
COUNTS = ("points","seen_035","seen_040","neighbor_040","shifted_035","shifted_040",
          "seen_070","seen_080","shifted_070","shifted_080")


def track_path(key, repeat, block):
    return SHM / "links" / f"{key}_{repeat:02}_{block:02}.npz"


@lru_cache(maxsize=1)
def path_encoder():
    library = ctypes.CDLL(str(HERE / "likelihood.so"))
    encode = library.encode_paths
    index = np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags="C_CONTIGUOUS")
    octets = np.ctypeslib.ndpointer(dtype=np.uint8, ndim=1, flags="C_CONTIGUOUS")
    encode.argtypes = [index, octets, ctypes.c_size_t, octets, octets]
    encode.restype = ctypes.c_size_t
    return encode


def ordered_paths(trees, links):
    starts = np.r_[0,np.cumsum([tree.n for tree in trees],dtype=np.int32)]
    size = int(starts[-1])
    encoded = []
    for gate in range(2):
        successor = np.full(size, -1, dtype=np.int32)
        steps = np.zeros(size, dtype=np.uint8)
        for frame, (next_index, _, hmm_bins) in enumerate(links):
            left,right = starts[frame:frame+2]
            valid = hmm_bins[gate]>=0
            successor[left:right][valid] = right+next_index[valid]
            steps[left:right][valid] = hmm_bins[gate,valid]
        input_flags = np.zeros(size,dtype=np.uint8)
        output = np.empty(2*size,dtype=np.uint8)
        length = path_encoder()(successor,steps,size,input_flags,output)
        encoded.append(output[:length].copy())
    return tuple(encoded)


def neighbors(trees, point_count, radius):
    return sum(tree.count_neighbors(tree,radius) for tree in trees) - point_count


def cross_neighbors(a, b, radius):
    return sum(x.count_neighbors(y,radius) for x,y in zip(a,b))


def summarize(points, cuts=()):
    trees = [spatial.cKDTree(p) for p in points]
    count = sum(len(p) for p in points)
    at_gate = [neighbors(trees,count,g) for g in GATES]
    at_double = [neighbors(trees,count,2*g) for g in GATES]
    counts = np.array([count,*at_gate,at_gate[-1],0,0,*at_double,0,0],dtype=np.int64)
    links = []
    for frame,(a,b) in enumerate(zip(trees[:-1],trees[1:])):
        index = np.full(a.n,-1,dtype=np.int32)
        bins = np.full((2,a.n),-1,dtype=np.int32)
        hmm_bins = np.full((2,a.n),-1,dtype=np.int16)
        if frame+1 not in cuts and a.n and b.n:
            candidates=a.sparse_distance_matrix(b,GATES[-1],output_type="ndarray")
            ordered=candidates[np.argsort(candidates["v"],kind="stable")]
            used=np.zeros(b.n,dtype=bool)
            for i,j,d in ordered.tolist():
                if index[i]==-1 and not used[j]:
                    used[j]=True
                    index[i]=j
                    for k,gate in enumerate(GATES):
                        if d<=gate:
                            bins[k,i]=min(np.searchsorted(EDGES[k],d*d,side="right")-1,N-1)
                            hmm_bins[k,i]=min(np.searchsorted(HMM_EDGES[k],d*d,side="right")-1,99)
        links.append((index,bins,hmm_bins))
    single=np.zeros((2,N),dtype=np.int64)
    paired=np.zeros((2,len(LAGS),N,N),dtype=np.int64)
    for frame,(next_index,bins,_) in enumerate(links):
        for k in range(2):
            valid=bins[k]>=0
            first,positions=bins[k,valid],next_index[valid]
            single[k]+=np.bincount(first,minlength=N)
            for lag in range(1,min(LAGS[-1]+1,len(links)-frame)):
                nxt,nxt_bin,_=links[frame+lag]
                valid=nxt_bin[k,positions]>=0
                first,positions=first[valid],positions[valid]
                if not len(first):
                    break
                if lag in LAGS:
                    codes=first*N+nxt_bin[k,positions]
                    paired[k,LAGS.index(lag)] += np.bincount(codes,minlength=N*N).reshape(N,N)
                positions=nxt[positions]
    paths=ordered_paths(trees,links)
    return counts,single,paired,trees,paths


def sum_stats(*items):
    totals=tuple(np.add.reduce([item[k] for item in items]) for k in range(3))
    paths=tuple(np.concatenate([item[4][gate] for item in items]) for gate in range(2))
    return (*totals,None,paths)


def union(a,b):
    return [np.concatenate((x,y),axis=0) for x,y in zip(a,b)]


def track_block(pair, pair_index, repeat, block):
    key = name_for(pair)
    unit = f"{key}_{repeat:02}_{block:02}"
    target = track_path(key, repeat, block)
    if target.is_file():
        return
    with measured("track_hmm",unit):
        model=[get_model(u) for u in pair]
        raw=[np.load(SHM/f"{name_for((u,))}.npy",mmap_mode="r") for u in pair]
        shift=round(LENGTH*(repeat+1)/9)
        size=BLOCK
        source=np.arange(block*BLOCK,block*BLOCK+size)
        donor=(source+shift)%LENGTH
        reset=tuple(np.flatnonzero(np.diff(donor)<0)+1)
        common=np.logical_and.reduce([m["mask"] for m in model])
        target_sigma=np.sqrt(np.mean(sum(2*m["sigma"]**2 for m in model)[common]))
        threshold=5*target_sigma
        rng=np.random.default_rng([SEED,pair_index,repeat,block])
        specs=recipes(pair)
        detected=[[] for _ in specs]
        for offset in range(0,size,CHUNK):
            sl=slice(offset,min(offset+CHUNK,size))
            real=[arr[times[sl]] for times in (source,donor) for arr in raw]
            fields=[noise_images(m,rng,len(real[0])) for m in model*2]
            for stream,spec in zip(detected,specs):
                response=augmented(real,fields,spec)
                stream.extend(locate(response,threshold,len(response)))
        if len(pair)==1:
            a,ax,added=detected
            s=summarize(a)
            donor_trees=[spatial.cKDTree(p) for p in ax]
            s[0][4:6]=[cross_neighbors(s[3],donor_trees,g) for g in GATES]
            s[0][8:10]=[cross_neighbors(s[3],donor_trees,2*g) for g in GATES]
            modes=(s,s,summarize(added,reset),s,summarize(union(a,ax),reset),s)
            density=(0,0)
        else:
            a,b,c,ax,bx,cx,aa,bb,cc=detected
            left,right,dense=summarize(a),summarize(b),summarize(c)
            points_a,points_b=summarize(union(a,ax),reset),summarize(union(b,bx),reset)
            modes=(sum_stats(left,right),dense,sum_stats(summarize(aa,reset),summarize(bb,reset)),
                   summarize(cc,reset),sum_stats(points_a,points_b),summarize(union(c,cx),reset))
            true_union=2*cross_neighbors(left[3],right[3],.40)+modes[0][0][3]
            density=(true_union,int(modes[4][0][3]))
        draft=target.with_suffix(".writing")
        sequences = {f"seq_{mode}_{gate}": value[4][gate]
                     for mode,value in enumerate(modes) for gate in range(2)}
        with draft.open("wb") as stream:
            np.savez(stream,counts=np.stack([m[0] for m in modes]),
                single=np.stack([m[1] for m in modes]),paired=np.stack([m[2] for m in modes]),
                q1_neighbor=np.array(density,dtype=np.int64),threshold=threshold,offset=shift,**sequences)
        draft.replace(target)
