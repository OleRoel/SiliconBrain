-- SPDX-FileCopyrightText: 2026 Ole Roel
-- SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-siliconbrain-output-exception
{-# LANGUAGE DataKinds #-}
{-# LANGUAGE TypeApplications #-}
{-# OPTIONS_GHC -Wno-x-partial -Wno-incomplete-uni-patterns #-}

-- | Cycle-accurate simulation of the generated Clash core (NNCore) on the
-- Avalon-MM bus, checked against the bit-exact golden vectors written by
-- nn-train (generated/golden.txt).
--
-- The bus traffic is pipelined like the host's fast path: while vector k
-- computes, vector k+1 is written into the other input buffer; right after
-- START of k+1, the results of k are read from their output buffer.
-- Odd vectors use the packed input window, even ones one write per input.
--
-- Set NN_SIM_VECTORS=N to limit the number of vectors (MNIST: ~51k cycles each).
-- Set NN_SIM_GOLDEN=FILE for another golden file (default generated/golden.txt;
-- `make sim CORE=stream` uses generated-stream/golden.txt, the fixfold core's).
module Main (main) where

import Clash.Prelude (Bit, BitVector, Signed, simulate, unbundle, unpack)
import Control.Monad (when)
import Data.Bits (testBit)
import Data.List (sortOn)
import Numeric (readHex)
import System.Environment (lookupEnv)
import System.Exit (exitFailure)
import Text.Printf (printf)

import NN.Engine (NNDom)
import qualified NNCore

-- | One bus cycle: (word address, read, write, writedata)
type BusIn = (BitVector 12, Bit, Bit, BitVector 32)

-- | What a read is expected to return (vector numbers are 1-based).
data Chk
  = Running Int      -- ^ STATUS right after START of vector k
  | Idle Int         -- ^ STATUS after the last vector
  | Ident | Hash
  | Cycles
  | Count Int        -- ^ DONE_COUNT while k is the last completed vector
  | Argmax Int
  | Out Int Int      -- ^ vector, output index

data Op = Wr Int Integer | Rd Int Chk | Nop

data Golden = Golden
  { gHash :: Integer
  , gInputs :: Int
  , gOutputs :: Int
  , gCycles :: Int
  , gVectors :: [([Integer], [Integer], Int)]
  }

parseGolden :: String -> Golden
parseGolden txt = Golden (hexVal "hash") (val "inputs") (val "outputs") (val "cycles") (vecs body)
  where
    ls = [words l | l <- lines txt, not (null l), head l /= '#']
    field k = head [v | (k' : v : _) <- ls, k' == k]
    val = read . field
    hexVal k = fst (head (readHex (drop 2 (field k))))
    body = [l | l@(k : _) <- ls, k == "in" || k == "out"]
    vecs (("in" : xs) : ("out" : ys) : rest) =
      let (outs, ["argmax", am]) = break (== "argmax") ys
       in (map read xs, map read outs, read am) : vecs rest
    vecs _ = []

toBus :: Op -> BusIn
toBus (Wr a d) = (fromIntegral a, 0, 1, fromInteger (d `mod` (2 ^ (32 :: Int))))
toBus (Rd a _) = (fromIntegral a, 1, 0, 0)
toBus Nop = (0, 0, 0, 0)

signed32 :: BitVector 32 -> Integer
signed32 bv = toInteger (unpack bv :: Signed 32)

-- | Buffer used by vector k (the core starts with FILL = 0).
bufOf :: Int -> Int
bufOf k = (k - 1) `mod` 2

main :: IO ()
main = do
  goldenPath <- maybe "generated/golden.txt" id <$> lookupEnv "NN_SIM_GOLDEN"
  g <- parseGolden <$> readFile goldenPath
  limit <- maybe (length (gVectors g)) read <$> lookupEnv "NN_SIM_VECTORS"
  let vectors = take limit (gVectors g)
      n = length vectors
      vec k = vectors !! (k - 1)
      writes k
        | k > n = []
        | odd k = [Wr (0xC00 + j) (packPair p) | (j, p) <- zip [0 ..] (pairs xs)]
        | otherwise = [Wr (0x400 + i) x | (i, x) <- zip [0 ..] xs]
        where (xs, _, _) = vec k
      packPair (lo, hi) = (hi `mod` 65536) * 65536 + lo `mod` 65536
      pairs (a : b : r) = (a, b) : pairs r
      pairs [a] = [(a, 0)]
      pairs [] = []
      results k =
        [Rd 0x0 Ident, Rd 0x3 Hash, Rd 0x7 Cycles, Rd (0x8 + bufOf k) (Argmax k), Rd 0xA (Count k)]
          ++ [Rd (0x800 + 0x200 * bufOf k + o) (Out k o) | o <- [0 .. gOutputs g - 1]]
      startOf k = [Wr 0x1 1, Nop, Rd 0x2 (Running k)]
      -- Segment k: START k, then (while k computes) read the results of k-1
      -- and write vector k+1, then wait for k to finish.
      segment k =
        let busy = startOf k ++ (if k > 1 then results (k - 1) else []) ++ writes (k + 1)
         in busy ++ replicate (gCycles g + 8 - length busy) Nop
      ops =
        replicate 4 Nop ++ writes 1 ++ concatMap segment [1 .. n]
          ++ results n ++ [Rd 0x2 (Idle n), Nop, Nop]
      outs = simulate @NNDom (\s -> let (a, r, w, d) = unbundle s in NNCore.core a r w d) (map toBus ops)
      -- readdata belongs to the read issued one cycle earlier
      responses = [(c, v) | (Rd _ c, v) <- zip ops (drop 1 outs ++ [0])]
      errs = concatMap (check g vectors) responses
      failedVecs = [k | (k, _) <- errs]
  mapM_ (\(k, e) -> printf "vector %d: %s\n" k e) (sortOn fst errs)
  mapM_
    (\k -> let (_, o, am) = vec k in
             when (k `notElem` failedVecs) $ printf "vector %d: OK  argmax %d  %s\n" k am (show (take 10 o)))
    [1 .. n]
  let bad = length (filter (`elem` failedVecs) [1 .. n])
  printf "%d/%d vectors bit-exact (pipelined, double-buffered)\n" (n - bad) n
  when (bad > 0 || 0 `elem` failedVecs) exitFailure

-- | Errors as (vector, message); vector 0 = not vector-specific.
check :: Golden -> [([Integer], [Integer], Int)] -> (Chk, BitVector 32) -> [(Int, String)]
check g vectors (c, v) = case c of
  Running k ->
    [ (k, printf "STATUS after START 0x%x: want BUSY, BUF=%d, FILL=%d" iv (bufOf k) (1 - bufOf k))
    | not (testBit v 0) || bit 2 /= bufOf k || bit 3 /= 1 - bufOf k ]
  Idle k ->
    [ (k, printf "final STATUS 0x%x: want DONE, not BUSY" iv) | testBit v 0 || not (testBit v 1) ]
  Ident -> [(0, printf "ID 0x%08x" iv) | iv /= 0x4E4E4334]
  Hash -> [(0, printf "HASH 0x%08x /= 0x%08x" iv (gHash g)) | iv /= gHash g]
  Cycles -> [(0, printf "CYCLES %d /= %d" iv (gCycles g)) | iv /= toInteger (gCycles g)]
  Count k -> [(k, printf "DONE_COUNT %d /= %d" iv k) | iv /= toInteger k]
  Argmax k -> let (_, _, am) = vectors !! (k - 1) in [(k, printf "ARGMAX %d /= %d" iv am) | iv /= toInteger am]
  Out k o ->
    let (_, os, _) = vectors !! (k - 1)
        e = os !! o
     in [(k, printf "OUTPUT[%d] %d /= %d" o (signed32 v) e) | signed32 v /= e]
  where
    iv = toInteger v
    bit i = if testBit v i then 1 else 0 :: Int
