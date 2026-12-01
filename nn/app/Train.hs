-- SPDX-FileCopyrightText: 2026 Ole Roel
-- SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-siliconbrain-output-exception
-- | nn-train: train a network, quantize it, and generate the Clash core.
--
--   nn-train switch                       4 -> 3 -> 2 switch/LED POC
--   nn-train mnist --hidden 64 --epochs 5 --jobs 8
--   nn-train mnist --backend accelerate --batch 64 --rate 0.1
--   nn-train onnx ../pytorch/out/mnist_mlp.onnx --frac 8   (-> ../build/onnx)
module Main (main) where

import Control.DeepSeq (force)
import Control.Exception (evaluate)
import Control.Monad (forM_, unless, when)
import Data.Bits (testBit)
import Data.List (intercalate, isPrefixOf)
import Data.Time.Clock (diffUTCTime, getCurrentTime)
import qualified Data.Vector as V
import qualified Data.Vector.Unboxed as U
import Options.Applicative
import System.Exit (exitFailure)
import System.IO (hFlush, stdout)
import System.Random (mkStdGen)
import Text.Printf (printf)

import NN.CodeGen
import NN.Data
import NN.Fixed
import NN.Network
import NN.Onnx
import NN.Train
import NN.TrainAcc

data Common = Common
  { cEpochs :: Int
  , cRate   :: Double
  , cSeed   :: Int
  , cFrac   :: Maybe Int
  , cOut    :: FilePath
  , cJobs   :: Int
  , cBackend :: String
  , cBatch  :: Int
  , cLanes  :: Int
  }

data Cmd
  = Switch Common Int
  | Mnist Common FilePath FilePath [Int] (Maybe Int)
  | Generate FilePath FilePath Int Bool Int Bool Int
  | OnnxImport FilePath FilePath (Maybe Int) FilePath Int

commonP :: Int -> Double -> Parser Common
commonP epochs rate =
  Common
    <$> option auto (long "epochs" <> value epochs <> showDefault <> help "Training epochs")
    <*> option auto (long "rate" <> value rate <> showDefault <> help "Learning rate")
    <*> option auto (long "seed" <> value 42 <> showDefault <> help "Random seed")
    <*> optional (option auto (long "frac" <> metavar "BITS" <> help "Fractional bits of the 16-bit fixed-point format (default: chosen from the value range)"))
    <*> strOption (long "out" <> value "generated" <> showDefault <> help "Output directory for NNCore.hs and side files")
    <*> option auto (long "jobs" <> value 1 <> showDefault <> help "Parallel workers (model averaging)")
    <*> strOption (long "backend" <> value "native" <> showDefault <> help "native (in-place per-sample SGD) or accelerate (mini-batch, Accelerate LLVM CPU)")
    <*> option auto (long "batch" <> value 64 <> showDefault <> help "Mini-batch size (accelerate backend)")
    <*> lanesP

lanesP :: Parser Int
lanesP =
  option (auto >>= \n -> if n >= 1 && n <= 128 then pure n else readerError "lanes must be 1..128")
    (long "lanes" <> value 64 <> showDefault <> help "Parallel MAC lanes of the generated core (1..128, one DSP multiplier each)")

cmdP :: Parser Cmd
cmdP =
  hsubparser $
    command "switch" (info switchP (progDesc "Four-switch OR demo (SW0|SW2, SW1|SW3)"))
      <> command "mnist" (info mnistP (progDesc "MNIST digits 784 -> hidden... -> 10"))
      <> command "onnx" (info onnxP (progDesc "Import a trained MNIST network from an ONNX file (Gemm/MatMul/Add/Relu chains) and generate the core"))
      <> command "generate" (info generateP (progDesc "Regenerate NNCore.hs, ROMs and golden.txt from an existing network.qnet (no retraining; e.g. another --lanes)"))
  where
    switchP = Switch <$> commonP 3000 0.05 <*> option auto (long "hidden" <> value 3 <> showDefault <> help "Hidden neurons")
    generateP =
      Generate
        <$> strOption (long "out" <> value "generated" <> showDefault <> help "Directory with network.qnet")
        <*> strOption (long "test" <> value "../data/mnist_test.parquet" <> showDefault <> help "MNIST test set (used for 784-input networks)")
        <*> lanesP
        <*> switch (long "sram-banks" <> help "Make each input bank a separate HDL module nn_in_bank (the ASIC flow replaces it with an SRAM macro)")
        <*> option (auto >>= \b -> if b >= 2 && b <= 16 then pure b else readerError "weight bits must be 2..16")
              (long "weight-bits" <> value 16 <> showDefault <> help "Stored weight width (weight = stored << per-layer shift)")
        <*> switch (long "requant" <> help "Round the weights to --weight-bits first (lossy; shifts chosen by test accuracy) and rewrite network.qnet")
        <*> option (auto >>= \l -> if l >= 0 && l <= 16 then pure l else readerError "rom split must be 0..16")
              (long "rom-split" <> metavar "LO" <> value 0 <> showDefault
                <> help "0: one weight ROM; LO > 0: two-stage weight ROM with 2^LO rows (for logic ROMs on an ASIC)")
    onnxP =
      OnnxImport
        <$> strArgument (metavar "MODEL.onnx")
        <*> strOption (long "test" <> value "../data/mnist_test.parquet" <> showDefault <> help "MNIST test set (accuracy, format choice, golden vectors)")
        <*> optional (option auto (long "frac" <> metavar "BITS" <> help "Fractional bits (default: chosen from the value range; the camera feeder needs 8)"))
        <*> strOption (long "out" <> value "../build/onnx" <> showDefault <> help "Output directory (the default leaves nn/generated, which the bitstream uses, alone)")
        <*> lanesP
    mnistP =
      Mnist
        <$> commonP 5 0.01
        <*> strOption (long "train" <> value "../data/mnist_train.parquet" <> showDefault <> help "Training set (Parquet or raw CSV)")
        <*> strOption (long "test" <> value "../data/mnist_test.parquet" <> showDefault <> help "Test set (Parquet or raw CSV)")
        <*> option (map read . words . map (\c -> if c == ',' then ' ' else c) <$> str)
              (long "hidden" <> value [64] <> metavar "N[,N..]" <> help "Hidden layer sizes (default 64)")
        <*> optional (option auto (long "limit" <> help "Use only the first N training rows"))

main :: IO ()
main = do
  cmd <- execParser (info (cmdP <**> helper) (fullDesc <> progDesc "Train an MLP and generate the Clash accelerator"))
  case cmd of
    Switch c nHidden -> trainSwitch c nHidden
    Generate dir testP lanes sram wbits requant romSplit -> do
      (q, ql0) <- readQNet (dir ++ "/network.qnet")
      let nIn = qIn (head ql0)
      mnist <-
        if nIn == 784
          then Just . Dataset "mnist" Classification [] <$> loadMnist testP Nothing
          else pure Nothing
      ql <- if requant then requantNet wbits q mnist ql0 else pure ql0
      let (name, acc, real) = case mnist of
            Just ds -> ("mnist", Just (quantAccuracy q ql ds), map (U.map (toFixed q) . fst) (goldenSamples (dsTest ds)))
            Nothing -> ("switch", Nothing, [U.fromList [if testBit k b then toFixed q 1 else 0 | b <- [0 .. nIn - 1]] | k <- [0 .. 2 ^ nIn - 1 :: Int]])
      writeGenerated dir q ql (GenInfo name acc (edgeVectors nIn ++ real) lanes sram wbits romSplit)
      printf "Wrote %s/NNCore.hs and golden.txt for network 0x%08x: %d lanes, %d cycles per inference\n"
        dir (netHash q ql) lanes (expectedCycles lanes ql)
    OnnxImport onnxP testP frac out lanes -> do
      (net, oi) <- importOnnx onnxP
      printf "Imported %s (%s, opset %d): %s\n" onnxP (oiProducer oi) (oiOpset oi) (intercalate " -> " (oiOps oi))
      forM_ (oiNotes oi) $ \n -> putStrLn ("  note: " ++ n)
      printf "Network %s\n" (intercalate " -> " (show (lIn (head net)) : [show (lOut l) ++ (if lAct l == Linear then "" else " (" ++ actName (lAct l) ++ ")") | l <- net]))
      unless (lIn (head net) == 784 && lOut (last net) == 10) $
        ioError (userError "only MNIST networks (784 inputs, 10 outputs) are supported for now")
      case lookup "input_scaling" (oiMeta oi) of
        Just s | "x = pixel / 252.45 + 0.01" `isPrefixOf` s -> pure ()
        Just s -> putStrLn ("warning: model input scaling '" ++ s ++ "' differs from x = pixel / 252.45 + 0.01 (camera feeder, nncore)")
        Nothing -> putStrLn "note: no input_scaling metadata; the model must expect x = pixel / 252.45 + 0.01"
      testSet <- loadMnist testP Nothing
      let c = Common 0 0 0 frac out 1 "native" 0 lanes
          ds = Dataset ("mnist, onnx " ++ reverse (takeWhile (/= '/') (reverse onnxP))) Classification [] testSet
          QFormat f = chooseFormat c net ds
      when (f /= 8) $ printf "note: Q%d.%d; the camera feeder (cam_nn_feeder) needs Q8.8, use --frac 8 for the camera path\n" (16 - f) f
      export c ds net (map (quantInput c net ds) (goldenSamples testSet)) False
    Mnist c trainP testP hiddenSizes limit -> do
      t0 <- getCurrentTime
      putStrLn ("Loading " ++ trainP ++ " and " ++ testP ++ " with DuckDB ...")
      trainSet <- loadMnist trainP limit
      testSet <- loadMnist testP Nothing
      t1 <- getCurrentTime
      printf "  %d training / %d test samples (%.1fs)\n" (length trainSet) (length testSet)
        (realToFrac (diffUTCTime t1 t0) :: Double)
      let ds = Dataset "mnist" Classification trainSet testSet
      net <- train c ds ([784] ++ hiddenSizes ++ [10])
      export c ds net (map (quantInput c net ds) (goldenSamples testSet)) False
  where
    quantInput c net ds (x, _) = U.map (toFixed (chooseFormat c net ds)) x

-- The switch POC: retry seeds until every combination is correct after
-- quantization (like SmallBrainWithReplit's refusal to export bad weights).
trainSwitch :: Common -> Int -> IO ()
trainSwitch c nHidden = go (0 :: Int)
  where
    ds = switchDataset
    go k
      | k >= 20 = putStrLn "switch: no seed converged; try more --epochs" >> exitFailure
      | otherwise = do
          let c' = c {cSeed = cSeed c + k}
          net <- train c' ds [4, nHidden, 2]
          let q = chooseFormat c' net ds
              qacc = quantAccuracy q (quantizeNet q net) ds
          if qacc < 1
            then printf "seed %d: only %.0f%% correct after quantization, retrying\n" (cSeed c') (qacc * 100) >> go (k + 1)
            else export c' ds net [U.map (toFixed q) x | (x, _) <- dsTest ds] True

train :: Common -> Dataset -> [Int] -> IO Network
train c ds sizes = do
  printf "Architecture %s, %d epochs, rate %g, %d job(s), seed %d, backend %s\n"
    (show sizes) (cEpochs c) (cRate c) (cJobs c) (cSeed c) (cBackend c)
  let cfg = TrainConfig (cRate c) (cJobs c) 1000
      samples = V.fromList (dsTrain ds)
      net0 = initNetwork (mkStdGen (cSeed c)) sizes
      verbose = dsTask ds == Classification
      -- Compiled once (on first use) and shared by all epochs.
      accStep = compileStep (dsTask ds) (cRate c) (cBatch c) net0
      accData = prepareData samples
      epoch e net = case cBackend c of
        "accelerate" ->
          let perm = shuffle (mkStdGen (cSeed c * 7919 + e)) (V.enumFromN 0 (V.length samples))
           in evaluate (force (trainEpochAcc accStep (cBatch c) accData perm net))
        "native" -> trainEpoch cfg (dsTask ds) (shuffle (mkStdGen (cSeed c * 7919 + e)) samples) net
        b -> ioError (userError ("unknown backend: " ++ b))
      loop net e
        | e > cEpochs c = pure net
        | otherwise = do
            t0 <- getCurrentTime
            net' <- epoch e net
            t1 <- getCurrentTime
            when verbose $ do
              printf "  epoch %d/%d  test accuracy %.2f%%  (%.1fs)\n" e (cEpochs c)
                (100 * accuracy (dsTask ds) (forward net') (dsTest ds))
                (realToFrac (diffUTCTime t1 t0) :: Double)
              hFlush stdout
            loop net' (e + 1)
  loop net0 1

-- | Round every layer's weights to @b@-bit multiples of 2^s. Per layer the
-- candidates are s0 (smallest shift without saturation) and s0 - 1 (one bit
-- finer, the largest weights saturate); with a test set the combination with
-- the best accuracy wins, otherwise s0.
requantNet :: Int -> QFormat -> Maybe Dataset -> [QLayer] -> IO [QLayer]
requantNet b q mds ql = do
  printf "Requantizing to %d-bit weights (original accuracy %s)\n" b (maybe "n/a" (pct . quantAccuracy q ql) mds)
  case mds of
    Nothing -> pure (zipWith (requantLayer b) (map s0 ql) ql)
    Just ds -> do
      let combos = mapM (\l -> [s0 l] ++ [s0 l - 1 | s0 l > 0]) ql
          scored = [(quantAccuracy q ql' ds, ss, ql') | ss <- combos, let ql' = zipWith (requantLayer b) ss ql]
      forM_ scored $ \(a, ss, _) -> printf "  shifts %s: %s\n" (unwords (map show ss)) (pct a)
      let (a, ss, best) = foldl1 (\x y -> if fst3 y > fst3 x then y else x) scored
      printf "Using shifts %s: %s\n" (unwords (map show ss)) (pct a)
      pure best
  where
    m l = U.maximum (U.map abs (qW l))
    s0 l = head [s | s <- [0 ..], all (\w -> fits (rnd s w)) [m l, negate (m l)]]
    rnd s w = if s == 0 then w else (w + 2 ^ (s - 1)) `div` 2 ^ s
    fits v = v >= -(2 ^ (b - 1)) && v < 2 ^ (b - 1)
    fst3 (x, _, _) = x
    pct x = printf "%.2f%%" (100 * x) :: String

-- | One test image per class (every ARGMAX index), then the first few.
goldenSamples :: [(U.Vector Double, U.Vector Double)] -> [(U.Vector Double, U.Vector Double)]
goldenSamples testSet = [head [s | s@(_, y) <- testSet, argmax y == k] | k <- [0 .. 9 :: Int]] ++ take 8 testSet

-- | Synthetic golden inputs that real data never produces: zero, full-scale
-- and alternating extremes saturate the accumulators and tend to create
-- tied outputs (checks first-max ARGMAX semantics); the LCG vector covers
-- arbitrary signed 16-bit values incl. the packed-write sign handling.
edgeVectors :: Int -> [U.Vector Int]
edgeVectors n =
  [ U.replicate n 0
  , U.replicate n 32767
  , U.replicate n (-32768)
  , U.generate n (\i -> if even i then 32767 else -32768)
  , U.fromList (take n (map (\s -> s `div` 65536 `mod` 65536 - 32768) (tail (iterate lcg 12345))))
  ]
  where
    lcg s = (s * 1103515245 + 12345) `mod` 2147483648

-- | Pick the most fractional bits such that weights, biases and all
-- activations seen on (part of) the test set fit with 2x headroom.
chooseFormat :: Common -> Network -> Dataset -> QFormat
chooseFormat c net ds = case cFrac c of
  Just f -> QFormat f
  Nothing ->
    let params = concat [U.toList (lW l) ++ U.toList (lB l) | l <- net]
        acts = concat [U.toList a | (x, _) <- take 500 (dsTest ds), a <- scanl (flip forwardLayer) x net]
        m = maximum (map abs (params ++ acts))
        fits f = 2 * m * 2 ^^ f < (32767 :: Double)
     in QFormat (last (4 : filter fits [4 .. 13]))

quantAccuracy :: QFormat -> [QLayer] -> Dataset -> Double
quantAccuracy q ql ds =
  accuracy (dsTask ds) (U.map (fromFixed q) . goldenForward q ql . U.map (toFixed q)) (dsTest ds)

export :: Common -> Dataset -> Network -> [U.Vector Int] -> Bool -> IO ()
export c ds net golden showAll = do
  let q@(QFormat f) = chooseFormat c net ds
      ql = quantizeNet q net
      facc = accuracy (dsTask ds) (forward net) (dsTest ds)
      qacc = quantAccuracy q ql ds
  printf "Float accuracy     : %.2f%%\n" (100 * facc)
  printf "Quantized accuracy : %.2f%%  (Q%d.%d, 16 bit)\n" (100 * qacc) (16 - f) f
  when showAll $
    forM_ (dsTest ds) $ \(x, y) -> do
      let out = U.map (fromFixed q) (goldenForward q ql (U.map (toFixed q) x))
      printf "  %s -> %s  target %s\n" (show (U.toList x)) (showVec out) (show (U.toList y))
  unless (qacc > 0) $ putStrLn "warning: quantized network gets nothing right"
  writeGenerated (cOut c) q ql (GenInfo (dsName ds) (Just qacc) (edgeVectors (qIn (head ql)) ++ golden) (cLanes c) False dataWidth 0)
  printf "Wrote %s/NNCore.hs (hash 0x%08x), network.qnet, golden.txt; %d lanes, %d HW cycles per inference\n"
    (cOut c) (netHash q ql) (cLanes c) (expectedCycles (cLanes c) ql)
  where
    showVec v = "[" ++ unwords [printf "%.3f" x | x <- U.toList v] ++ "]"
