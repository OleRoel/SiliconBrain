-- SPDX-FileCopyrightText: 2026 Ole Roel
-- SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-siliconbrain-output-exception
-- | Fixed-point quantization and the bit-exact golden model of the hardware.
--
-- The FPGA engine (clash/NN/Engine.hs) implements exactly 'goldenForward':
--
--   acc    = (bias << f) + sum_i x[i] * w[o][i]      (exact, 48-bit in HW)
--   result = saturate16 (acc >> f)                   (arithmetic shift = floor)
--   result = activateQ act result                    (per layer, e.g. ReLU)
--
-- All values are signed 16-bit with @f@ fractional bits (Q(16-f).f).
--
-- Narrower weight storage (e.g. 8 bit for the ASIC) keeps this model: a
-- layer's weights are stored as @w = m << s@ with an m of @b@ bits and one
-- shift s per layer, so qW still holds the 16-bit values w ('weightShift').
module NN.Fixed
  ( QFormat (..)
  , QLayer (..)
  , dataWidth
  , toFixed
  , fromFixed
  , quantizeNet
  , goldenForward
  , activateQ
  , actCode
  , netHash
  , weightShift
  , requantLayer
  ) where

import Data.Bits (shiftL, shiftR, xor, (.&.))
import Data.Word (Word32)
import qualified Data.Vector.Unboxed as U

import NN.Network

dataWidth :: Int
dataWidth = 16

newtype QFormat = QFormat {qFrac :: Int}
  deriving (Eq, Show)

data QLayer = QLayer
  { qIn   :: !Int
  , qOut  :: !Int
  , qAct  :: !Act
  , qW    :: !(U.Vector Int) -- ^ output-major, raw 16-bit values
  , qB    :: !(U.Vector Int)
  }
  deriving (Show)

sat16 :: Int -> Int
sat16 = max (-32768) . min 32767

-- | Round to nearest (ties up) and saturate. Uses @floor (x*2^f + 0.5)@ so
-- that C code doing the same computation gets identical values.
toFixed :: QFormat -> Double -> Int
toFixed (QFormat f) x
  | isNaN x = 0
  | otherwise = sat16 (floor (min 1e9 (max (-1e9) (x * 2 ^^ f + 0.5))))

fromFixed :: QFormat -> Int -> Double
fromFixed (QFormat f) v = fromIntegral v / 2 ^^ f

quantizeNet :: QFormat -> Network -> [QLayer]
quantizeNet q = map $ \l ->
  QLayer
    { qIn = lIn l
    , qOut = lOut l
    , qAct = lAct l
    , qW = U.map (toFixed q) (lW l)
    , qB = U.map (toFixed q) (lB l)
    }

goldenForward :: QFormat -> [QLayer] -> U.Vector Int -> U.Vector Int
goldenForward (QFormat f) layers x0 = foldl step x0 layers
  where
    step x (QLayer nIn nOut act w b) =
      U.generate nOut $ \o ->
        let row = U.unsafeSlice (o * nIn) nIn w
            acc = (U.unsafeIndex b o `shiftL` f) + U.sum (U.zipWith (*) row x)
            r = sat16 (acc `shiftR` f)
         in activateQ act r

-- | Activation on a saturated 16-bit result (the engine's write-back stage).
activateQ :: Act -> Int -> Int
activateQ Linear r = r
activateQ ReLU r = max 0 r
activateQ (LeakyReLU k) r = if r < 0 then r `shiftR` k else r -- floor, like the engine

-- | Activation in 'netHash'. Linear = 0 and ReLU = 1 are the former Bool
-- encoding, so existing hashes (bitstreams, network.qnet) stay valid.
actCode :: Act -> Int
actCode Linear = 0
actCode ReLU = 1
actCode (LeakyReLU k) = 0x100 + k

-- | Smallest shift s such that every weight of the layer is exactly
-- @m << s@ with a signed @b@-bit m (Nothing: not representable; see
-- 'requantLayer'). Always @Just 0@ for b = 16.
weightShift :: Int -> QLayer -> Maybe Int
weightShift b l = case filter fits [0 .. dataWidth - b] of
  s : _ -> Just s
  [] -> Nothing
  where
    fits s = U.all (\w -> w .&. (2 ^ s - 1) == 0 && inRange (w `shiftR` s)) (qW l)
    inRange m = m >= -(2 ^ (b - 1)) && m < 2 ^ (b - 1)

-- | Lossy: round the weights to signed @b@-bit multiples of @2^s@ (round to
-- nearest, ties up, like 'toFixed'; saturated to the b-bit range).
requantLayer :: Int -> Int -> QLayer -> QLayer
requantLayer b s l = l {qW = U.map q (qW l)}
  where
    q w = (`shiftL` s) . max (-(2 ^ (b - 1))) . min (2 ^ (b - 1) - 1) $
      if s == 0 then w else (w + 2 ^ (s - 1)) `shiftR` s

-- | FNV-1a hash over format, shape and all parameters. Stored in the
-- hardware (NET_HASH register) and the model file so the CLI can check that
-- the FPGA image matches.
netHash :: QFormat -> [QLayer] -> Word32
netHash (QFormat f) layers = U.foldl' step 2166136261 (U.fromList allWords)
  where
    allWords =
      f
        : concat
          [ [qIn l, qOut l, actCode (qAct l)] ++ U.toList (qW l) ++ U.toList (qB l)
          | l <- layers
          ]
    step :: Word32 -> Int -> Word32
    step h v =
      let byte k = fromIntegral ((v `shiftR` (8 * k)) .&. 0xFF) :: Word32
       in foldl (\acc k -> (acc `xor` byte k) * 16777619) h [0, 1]
