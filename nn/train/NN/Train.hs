-- SPDX-FileCopyrightText: 2026 Ole Roel
-- SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-siliconbrain-output-exception
{-# LANGUAGE BangPatterns #-}

-- | Stochastic gradient descent with backpropagation.
--
-- Hidden layers use ReLU, the output layer is linear. Classification uses
-- softmax + cross-entropy, regression uses mean squared error. Updates are
-- done in place (mutable unboxed vectors) per sample. With @jobs > 1@ the
-- data is split into shards that are trained in parallel from the same
-- weights and averaged every @syncEvery@ samples per worker (model averaging,
-- as in SmallBrainWithReplit's TrainMNISTParallel).
module NN.Train
  ( TrainConfig (..)
  , initNetwork
  , trainEpoch
  , shuffle
  , accuracy
  ) where

import Control.Concurrent.Async (mapConcurrently)
import Control.DeepSeq (force)
import Control.Exception (evaluate)
import Control.Monad
import Control.Monad.ST
import qualified Data.Vector as V
import qualified Data.Vector.Mutable as VM
import qualified Data.Vector.Unboxed as U
import qualified Data.Vector.Unboxed.Mutable as UM
import System.Random

import NN.Data
import NN.Network

data TrainConfig = TrainConfig
  { tcRate      :: !Double
  , tcJobs      :: !Int
  , tcSyncEvery :: !Int
  }

-- | He initialisation (Gaussian, std = sqrt (2 / fan_in)), zero biases.
initNetwork :: StdGen -> [Int] -> Network
initNetwork g0 sizes = go g0 (zip3 sizes (drop 1 sizes) [1 :: Int ..])
  where
    nLayers = length sizes - 1
    go _ [] = []
    go g ((nIn, nOut, k) : rest) =
      let (g1, g2) = split g
          std = sqrt (2 / fromIntegral nIn)
          ws = U.fromListN (nIn * nOut) (map (* std) (gaussians g1))
          act = if k == nLayers then Linear else ReLU
       in Layer nIn nOut act ws (U.replicate nOut 0) : go g2 rest

gaussians :: StdGen -> [Double]
gaussians g =
  let (u1, g1) = uniformR (1e-12, 1) g
      (u2, g2) = uniformR (0, 1) g1
      r = sqrt (-2 * log u1)
   in r * cos (2 * pi * u2) : r * sin (2 * pi * u2) : gaussians g2

shuffle :: StdGen -> V.Vector a -> V.Vector a
shuffle g0 v = V.modify (\mv -> go mv g0 (VM.length mv - 1)) v
  where
    go mv g i
      | i <= 0 = pure ()
      | otherwise = do
          let (j, g') = uniformR (0, i) g
          VM.swap mv i j
          go mv g' (i - 1)

-- | One pass over the (already shuffled) samples.
trainEpoch :: TrainConfig -> Task -> V.Vector Sample -> Network -> IO Network
trainEpoch cfg task samples net
  | tcJobs cfg <= 1 = evaluate (force (sgd cfg task samples net))
  | otherwise = foldM round' net [0, roundSize .. V.length samples - 1]
  where
    jobs = tcJobs cfg
    roundSize = jobs * tcSyncEvery cfg
    round' n start = do
      let chunk = V.slice start (min roundSize (V.length samples - start)) samples
          shards = [V.ifilter (\i _ -> i `mod` jobs == j) chunk | j <- [0 .. jobs - 1]]
      nets <- mapConcurrently (\s -> evaluate (force (sgd cfg task s n))) (filter (not . V.null) shards)
      evaluate (force (average nets))

average :: [Network] -> Network
average nets = foldr1 (zipWith add) nets `scaleBy` (1 / fromIntegral (length nets))
  where
    add a b = a {lW = U.zipWith (+) (lW a) (lW b), lB = U.zipWith (+) (lB a) (lB b)}
    scaleBy ls k = [l {lW = U.map (* k) (lW l), lB = U.map (* k) (lB l)} | l <- ls]

-- ---------------------------------------------------------------------------
-- In-place SGD
-- ---------------------------------------------------------------------------

data MLayer s = MLayer !Int !Int !Act !(UM.MVector s Double) !(UM.MVector s Double)

sgd :: TrainConfig -> Task -> V.Vector Sample -> Network -> Network
sgd cfg task samples net = runST $ do
  mls <- forM net $ \(Layer i o a w b) -> MLayer i o a <$> U.thaw w <*> U.thaw b
  V.forM_ samples $ \(x, y) -> step (tcRate cfg) task mls x y
  forM mls $ \(MLayer i o a w b) -> Layer i o a <$> U.freeze w <*> U.freeze b

-- | Forward pass keeping (input, pre-activation) of every layer.
forwardM :: [MLayer s] -> U.Vector Double -> ST s ([(U.Vector Double, U.Vector Double)], U.Vector Double)
forwardM [] x = pure ([], x)
forwardM (MLayer nIn nOut act w b : rest) x = do
  z <- U.generateM nOut $ \o -> do
    bo <- UM.unsafeRead b o
    let base = o * nIn
        go !i !acc
          | i == nIn = pure acc
          | otherwise = do
              wi <- UM.unsafeRead w (base + i)
              go (i + 1) (acc + wi * U.unsafeIndex x i)
    go 0 bo
  let a = U.map (activate act) z
  (trace, out) <- forwardM rest a
  pure ((x, z) : trace, out)

step :: Double -> Task -> [MLayer s] -> U.Vector Double -> U.Vector Double -> ST s ()
step eta task mls x y = do
  (trace, out) <- forwardM mls x
  let deltaOut = case task of
        Classification ->
          let m = U.maximum out
              e = U.map (\v -> exp (v - m)) out
              s = U.sum e
           in U.zipWith (\ei yi -> ei / s - yi) e y
        Regression -> U.zipWith (-) out y
  backward (reverse (zip mls trace)) deltaOut
  where
    backward [] _ = pure ()
    backward ((MLayer nIn nOut _ w b, (xin, _)) : earlier) delta = do
      -- Propagate with the old weights before updating them.
      prevDelta <- case earlier of
        [] -> pure U.empty
        ((MLayer _ _ actPrev _ _, (_, zPrev)) : _) -> do
          acc <- UM.replicate nIn 0
          forM_ [0 .. nOut - 1] $ \o -> do
            let d = U.unsafeIndex delta o
            when (d /= 0) $ forM_ [0 .. nIn - 1] $ \i -> do
              wi <- UM.unsafeRead w (o * nIn + i)
              UM.unsafeModify acc (+ wi * d) i
          dp <- U.unsafeFreeze acc
          pure $
            if actPrev == Linear
              then dp
              else U.zipWith (\v zv -> v * actDeriv actPrev zv) dp zPrev
      forM_ [0 .. nOut - 1] $ \o -> do
        let d = eta * U.unsafeIndex delta o
        when (d /= 0) $ do
          UM.unsafeModify b (subtract d) o
          forM_ [0 .. nIn - 1] $ \i ->
            UM.unsafeModify w (subtract (d * U.unsafeIndex xin i)) (o * nIn + i)
      backward earlier prevDelta

-- | Classification: fraction with correct argmax.
--   Regression: fraction whose outputs all land on the right side of 0.5.
accuracy :: Task -> (U.Vector Double -> U.Vector Double) -> [Sample] -> Double
accuracy task f samples =
  fromIntegral (length (filter ok samples)) / fromIntegral (max 1 (length samples))
  where
    ok (x, y) = case task of
      Classification -> argmax (f x) == argmax y
      Regression -> U.and (U.zipWith (\o t -> (o >= 0.5) == (t >= 0.5)) (f x) y)
