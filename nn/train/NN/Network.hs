-- SPDX-FileCopyrightText: 2026 Ole Roel
-- SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-siliconbrain-output-exception
-- | Dense feed-forward networks in double precision.
--
-- Weights are stored output-major: row @o@ holds the @lIn@ incoming weights
-- of neuron @o@. This is the same order the hardware reads them from ROM.
module NN.Network
  ( Act (..)
  , actName
  , actFromName
  , knownActs
  , activate
  , actDeriv
  , Layer (..)
  , Network
  , netShape
  , forward
  , forwardLayer
  , argmax
  , fromBrain
  ) where

import Control.DeepSeq (NFData (..))
import Data.List (transpose)
import qualified Data.Vector.Unboxed as U

-- | Activation of a layer. A new one needs: 'activate', 'actDeriv',
-- 'actName' and 'actFromName' here, 'actCode' and 'activateQ' in NN.Fixed,
-- 'Activation' and 'activation' in NN.Engine (plus 'engineAct' and
-- 'actComment' in NN.CodeGen), the C reference models (nnc_act_* in
-- sw/include/nn_core_regs.h), the ONNX operator in NN.Onnx and the Python
-- check (pytorch/src/mnist_mlp/fixed.py).
data Act
  = ReLU
  | Linear
  | LeakyReLU !Int -- ^ slope 2^-k for negative inputs, k = 1..15
  deriving (Eq, Show)

-- | Name in network.qnet and the C tools ("leaky3" = slope 1/8).
actName :: Act -> String
actName ReLU = "relu"
actName Linear = "none"
actName (LeakyReLU k) = "leaky" ++ show k

actFromName :: String -> Maybe Act
actFromName "relu" = Just ReLU
actFromName "none" = Just Linear
actFromName s = case splitAt 5 s of
  ("leaky", ds) | not (null ds), all (`elem` ['0' .. '9']) ds, length ds <= 2, read ds `elem` [1 .. 15 :: Int] -> Just (LeakyReLU (read ds))
  _ -> Nothing

knownActs :: String
knownActs = "none, relu, leaky1 .. leaky15"

data Layer = Layer
  { lIn  :: !Int
  , lOut :: !Int
  , lAct :: !Act
  , lW   :: !(U.Vector Double) -- ^ lOut * lIn, output-major
  , lB   :: !(U.Vector Double) -- ^ lOut
  }
  deriving (Show)

instance NFData Layer where
  rnf (Layer _ _ _ w b) = w `seq` b `seq` ()

type Network = [Layer]

-- | Layer sizes, e.g. @[784, 64, 10]@.
netShape :: Network -> [Int]
netShape [] = []
netShape ls@(l : _) = lIn l : map lOut ls

activate :: Act -> Double -> Double
activate ReLU x = max 0 x
activate Linear x = x
activate (LeakyReLU k) x = if x < 0 then x / 2 ^ k else x

-- | Derivative with respect to the pre-activation z.
actDeriv :: Act -> Double -> Double
actDeriv ReLU z = if z > 0 then 1 else 0
actDeriv Linear _ = 1
actDeriv (LeakyReLU k) z = if z > 0 then 1 else 1 / 2 ^ k

forwardLayer :: Layer -> U.Vector Double -> U.Vector Double
forwardLayer (Layer nIn nOut act w b) x =
  U.generate nOut $ \o ->
    let row = U.unsafeSlice (o * nIn) nIn w
     in activate act (U.unsafeIndex b o + U.sum (U.zipWith (*) row x))

forward :: Network -> U.Vector Double -> U.Vector Double
forward net x = foldl (flip forwardLayer) x net

argmax :: (U.Unbox a, Ord a) => U.Vector a -> Int
argmax = U.maxIndex

-- | Import a network from SmallBrainWithReplit's 'BrainTrain.Brain'
-- (@[(bias, weights)]@ with input-major weights and ReLU on every layer),
-- so its Accelerate / parallel trainers can feed this code generator.
fromBrain :: [([Double], [[Double]])] -> Network
fromBrain = map toLayer
  where
    toLayer (bias, inputMajor) =
      let rows = transpose inputMajor -- output-major
       in Layer
            { lIn = length inputMajor
            , lOut = length bias
            , lAct = ReLU
            , lW = U.fromList (concat rows)
            , lB = U.fromList bias
            }
