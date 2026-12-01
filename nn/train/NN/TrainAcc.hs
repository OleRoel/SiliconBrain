-- SPDX-FileCopyrightText: 2026 Ole Roel
-- SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-siliconbrain-output-exception
-- | Mini-batch SGD with Accelerate (LLVM CPU backend), for comparing
-- performance with the in-place per-sample trainer in "NN.Train".
--
-- The whole network lives in one flat parameter vector (per layer: weights
-- output-major, then biases - the same order as 'Layer'). Layer offsets are
-- static Haskell values, so one training step for any number of layers is a
-- single Accelerate function
--
--   params -> all inputs (N x in) -> all targets (N x out) -> batch indices (B) -> params'
--
-- run for every batch by an 'A.awhile' loop inside Accelerate, so a whole
-- epoch is ONE compiled call ('CPU.runN', compiled once):
--
--   params -> all inputs -> all targets -> shuffled indices -> params'
--
-- The dataset is converted to Accelerate arrays once ('prepareData'); each
-- loop iteration gathers its batch from the index permutation. Gradients are
-- averaged over the batch, so this needs a larger learning rate than
-- per-sample SGD (e.g. --rate 0.1). An incomplete last batch is skipped.
module NN.TrainAcc
  ( AccStep
  , AccData
  , compileStep
  , prepareData
  , trainEpochAcc
  ) where

import Data.Array.Accelerate (Acc, Exp, Matrix, Vector, Z (..), (:.) (..))
import qualified Data.Array.Accelerate as A
import qualified Data.Array.Accelerate.LLVM.Native as CPU
import qualified Data.Vector as V
import qualified Data.Vector.Unboxed as U

import NN.Data (Sample, Task (..))
import NN.Network

-- | One compiled epoch: params -> inputs -> targets -> permutation -> params.
type AccStep = Vector Double -> Matrix Double -> Matrix Double -> Vector Int -> Vector Double

-- | Whole dataset as Accelerate arrays (inputs, targets).
data AccData = AccData !(Matrix Double) !(Matrix Double)

-- | Convert all samples once (flat unboxed vectors, no intermediate lists).
prepareData :: V.Vector Sample -> AccData
prepareData samples = AccData (toM fst) (toM snd)
  where
    n = V.length samples
    toM f =
      let c = U.length (f (V.head samples))
          flat = U.concat (map f (V.toList samples))
       in A.fromFunction (Z :. n :. c) (\(Z :. i :. j) -> U.unsafeIndex flat (i * c + j))

-- | Static layout of one layer inside the flat parameter vector.
data LS = LS {lsIn, lsOut, lsWOff, lsBOff :: Int, lsRelu :: Bool}

layout :: Network -> [LS]
layout = go 0
  where
    go _ [] = []
    go off (l : ls) =
      let nw = lIn l * lOut l
       in LS (lIn l) (lOut l) off (off + nw) (lAct l == ReLU) : go (off + nw + lOut l) ls

-- | Compile the training step for this network shape (done once, lazily).
compileStep :: Task -> Double -> Int -> Network -> AccStep
compileStep task eta batch net
  | any (\l -> lAct l `notElem` [ReLU, Linear]) net = error "accelerate backend: only ReLU and linear layers"
  | otherwise = CPU.runN (epochAcc task (eta / fromIntegral batch) (layout net) batch)

-- | All batches of one epoch in a loop inside Accelerate.
epochAcc
  :: Task -> Double -> [LS] -> Int
  -> Acc (Vector Double) -> Acc (Matrix Double) -> Acc (Matrix Double) -> Acc (Vector Int)
  -> Acc (Vector Double)
epochAcc task k ls batch p0 xAll yAll perm = pFinal
  where
    b = A.constant batch
    nb = A.length perm `A.div` b
    cond st =
      let (_, i) = A.unlift st :: (Acc (Vector Double), Acc (A.Scalar Int))
       in A.unit (A.the i A.< nb)
    body st =
      let (p, i) = A.unlift st :: (Acc (Vector Double), Acc (A.Scalar Int))
          idx = A.take b (A.drop (A.the i * b) perm)
       in A.lift (stepAcc task k ls p xAll yAll idx, A.map (+ 1) i)
    start = A.lift (p0, A.unit (0 :: Exp Int))
    (pFinal, _) = A.unlift (A.awhile cond body start) :: (Acc (Vector Double), Acc (A.Scalar Int))

-- | a (m x k) times b^T (b is n x k): m x n.
mmT :: Acc (Matrix Double) -> Acc (Matrix Double) -> Acc (Matrix Double)
mmT a b =
  let (Z :. m :. _) = A.unlift (A.shape a) :: Z :. Exp Int :. Exp Int
      (Z :. n :. _) = A.unlift (A.shape b) :: Z :. Exp Int :. Exp Int
   in A.sum $
        A.zipWith (*)
          (A.replicate (A.lift (Z :. A.All :. n :. A.All)) a)
          (A.replicate (A.lift (Z :. m :. A.All :. A.All)) b)

-- | Broadcast a row vector over all rows.
rows :: Acc (Matrix Double) -> Acc (Vector Double) -> Acc (Matrix Double)
rows like v =
  let (Z :. r :. _) = A.unlift (A.shape like) :: Z :. Exp Int :. Exp Int
   in A.replicate (A.lift (Z :. r :. A.All)) v

-- | Broadcast a per-row value over all columns.
cols :: Acc (Matrix Double) -> Acc (Vector Double) -> Acc (Matrix Double)
cols like v =
  let (Z :. _ :. c) = A.unlift (A.shape like) :: Z :. Exp Int :. Exp Int
   in A.replicate (A.lift (Z :. A.All :. c)) v

softmax :: Acc (Matrix Double) -> Acc (Matrix Double)
softmax z =
  let e = A.zipWith (\v m -> exp (v - m)) z (cols z (A.maximum z))
   in A.zipWith (/) e (cols e (A.sum e))

stepAcc
  :: Task -> Double -> [LS]
  -> Acc (Vector Double) -> Acc (Matrix Double) -> Acc (Matrix Double) -> Acc (Vector Int)
  -> Acc (Vector Double)
stepAcc task k ls p xAll yAll idx = foldr1 (A.++) (concatMap update grads)
  where
    -- Gather the batch rows idx[0..B-1] from the full dataset.
    gather m =
      let (Z :. _ :. c) = A.unlift (A.shape m) :: Z :. Exp Int :. Exp Int
          b = A.length idx
       in A.backpermute (A.lift (Z :. b :. c))
            (\ix -> let (Z :. i :. j) = A.unlift ix :: Z :. Exp Int :. Exp Int
                     in A.lift (Z :. idx A.! A.index1 i :. j))
            m
    x = gather xAll
    y = gather yAll
    slice off n = A.take (A.constant n) (A.drop (A.constant off) p)
    params = [ (l, A.reshape (A.constant (Z :. lsOut l :. lsIn l)) (slice (lsWOff l) (lsOut l * lsIn l))
               , slice (lsBOff l) (lsOut l))
             | l <- ls ]

    -- Forward pass, keeping (layer input, pre-activation) per layer.
    fwd _ [] = []
    fwd a ((l, w, b) : rest) =
      let z = A.zipWith (+) (mmT a w) (rows a b)
          a' = if lsRelu l then A.map (A.max 0) z else z
       in (a, z) : fwd a' rest
    trace = fwd x params

    zOut = snd (last trace)
    dOut = case task of
      Classification -> A.zipWith (-) (softmax zOut) y
      Regression -> A.zipWith (-) zOut y

    -- Backward pass from the output layer, collecting (w, b, gW, gB).
    back [] _ acc = acc
    back (((_, w, b), (aIn, _)) : earlier) d acc =
      let gW = mmT (A.transpose d) (A.transpose aIn) -- out x in
          gB = A.sum (A.transpose d)
          dPrev = case earlier of
            [] -> d
            (((lp, _, _), (_, zp)) : _) ->
              let dp = mmT d (A.transpose w) -- B x in
               in if lsRelu lp then A.zipWith (\v z -> A.cond (z A.> 0) v 0) dp zp else dp
       in back earlier dPrev ((w, b, gW, gB) : acc)
    grads = back (reverse (zip params trace)) dOut []

    kc = A.constant k
    update (w, b, gW, gB) =
      [ A.flatten (A.zipWith (\v g -> v - kc * g) w gW)
      , A.zipWith (\v g -> v - kc * g) b gB ]

-- | One pass in mini-batches, visiting samples in the order of @perm@
-- (a shuffled permutation of 0 .. N-1).
trainEpochAcc :: AccStep -> Int -> AccData -> V.Vector Int -> Network -> Network
trainEpochAcc epoch batch (AccData xs ys) perm net = fromFlat (epoch (toFlat net) xs ys idx)
  where
    n = (V.length perm `div` batch) * batch -- skip an incomplete last batch
    idx = A.fromList (Z :. n) (V.toList (V.take n perm))
    toFlat n =
      let xs = concat [U.toList (lW l) ++ U.toList (lB l) | l <- n]
       in A.fromList (Z :. length xs) xs
    fromFlat p = rebuild net (A.toList p)
    rebuild [] _ = []
    rebuild (l : rest) xs =
      let nw = lIn l * lOut l
          (w, xs1) = splitAt nw xs
          (b, xs2) = splitAt (lOut l) xs1
       in l {lW = U.fromList w, lB = U.fromList b} : rebuild rest xs2
