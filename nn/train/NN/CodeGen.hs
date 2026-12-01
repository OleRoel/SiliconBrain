-- SPDX-FileCopyrightText: 2026 Ole Roel
-- SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-siliconbrain-output-exception
-- | Generates the Clash top module @NNCore.hs@ for a trained, quantized
-- network, plus side files used by the tests and the C tools:
--
--   NNCore.hs        layer table + weight/bias ROMs injected into NN.Engine
--   NNCore.weights   (large nets only) ROM contents, loaded by Template Haskell;
--                    one ROM word (= one weight per lane) per line
--   NNCore.biases
--   network.qnet     quantized network (C mock backend, documentation)
--   golden.txt       bit-exact input/output vectors (Clash sim, board selftest)
module NN.CodeGen
  ( GenInfo (..)
  , writeGenerated
  , writeGolden
  , readQNet
  , expectedCycles
  , laneWords
  ) where

import Control.Monad (unless)
import Data.Bits (shiftR)
import Data.List (intercalate)
import Data.Maybe (fromMaybe)
import Data.Word (Word32)
import qualified Data.Vector.Unboxed as U
import Numeric (showHex)
import System.Directory (createDirectoryIfMissing, doesFileExist, removeFile)
import System.FilePath ((</>))

import NN.Fixed
import NN.Network (Act (..), actFromName, actName, knownActs)

data GenInfo = GenInfo
  { giDataset  :: String
  , giAccuracy :: Maybe Double -- ^ quantized accuracy on the test set
  , giGolden   :: [U.Vector Int] -- ^ raw input vectors for golden.txt
  , giLanes    :: Int -- ^ parallel MAC lanes of the generated core
  , giSramBanks :: Bool -- ^ input banks as separate HDL modules (ASIC SRAM macros)
  , giWeightBits :: Int -- ^ stored weight width (16; 8 for the ASIC, see 'weightShift')
  , giRomSplit :: Int -- ^ 0: one weight ROM (latency 1); lo > 0: two-stage ROM with
                      -- 2^lo rows (NN.Engine.romSplit, for logic ROMs on an ASIC)
  }

-- | Above this many parameters, ROM contents go to side files instead of
-- being inlined into NNCore.hs (keeps GHC/Clash compile times reasonable).
inlineLimit :: Int
inlineLimit = 4096

-- | Cycles the engine is busy. Per group of up to @lanes@ neurons: one
-- cycle per input, 2 pipeline-wait cycles, one write-back cycle per neuron,
-- 2 tail cycles (see NN.Engine).
expectedCycles :: Int -> [QLayer] -> Int
expectedCycles lanes ls = sum [groups l * (qIn l + 4) + qOut l | l <- ls]
  where groups l = (qOut l + lanes - 1) `div` lanes

-- | Weight ROM words: per layer, per group of @lanes@ neurons, per input one
-- word holding the stored weight (@w >> s@, s = the layer's shift) of every
-- lane (lane 0 first; zero for lanes past the last neuron).
laneWords :: Int -> [(Int, QLayer)] -> [[Int]]
laneWords lanes ls =
  [ [ if o < qOut l then (qW l U.! (o * qIn l + i)) `shiftR` s else 0 | j <- [0 .. lanes - 1], let o = g * lanes + j ]
  | (s, l) <- ls
  , g <- [0 .. (qOut l + lanes - 1) `div` lanes - 1]
  , i <- [0 .. qIn l - 1]
  ]

hex32 :: Word32 -> String
hex32 h = "0x" ++ let s = showHex h "" in replicate (8 - length s) '0' ++ s

writeGenerated :: FilePath -> QFormat -> [QLayer] -> GenInfo -> IO ()
writeGenerated dir q@(QFormat f) layers info = do
  createDirectoryIfMissing True dir
  firstLayer <- case layers of
    l : _ -> pure l
    [] -> ioError (userError "writeGenerated: network has no layers")
  let wb = giWeightBits info
  shifts <- case mapM (weightShift wb) layers of
    Just ss -> pure ss
    Nothing -> ioError (userError ("writeGenerated: weights do not fit " ++ show wb
                                   ++ " bit (use generate --requant)"))
  let sizes = qIn firstLayer : map qOut layers
      offsets = scanl (+) 0 sizes
      -- Activation memory holds the hidden layers only: layer 0 reads the
      -- input buffer, the last layer writes the output buffer.
      hidOffsets = scanl (+) 0 (map qOut (init layers))
      actMem = max 1 (last hidOffsets)
      srcOffs = 0 : hidOffsets
      dstOffs = take (length layers - 1) hidOffsets ++ [0]
      lanes = giLanes info
      allW = concatMap (U.toList . qW) layers
      allB = concatMap (U.toList . qB) layers
      wWords = laneWords lanes (zip shifts layers)
      -- lane 0 in the most significant wb bits (= head of the unpacked Vec)
      packWord = foldl (\acc v -> acc * 2 ^ wb + toInteger (v `mod` 2 ^ wb)) (0 :: Integer)
      split = giRomSplit info
      -- (the two-stage ROM is always loaded from the side file)
      inline = split == 0 && length allW + length allB <= inlineLimit
      splitK = (length wWords + 2 ^ split - 1) `div` 2 ^ split
      h = netHash q layers
      nIn = qIn firstLayer
      nOut = last sizes
      fmtName = "Q" ++ show (dataWidth - f) ++ "." ++ show f
      archStr = intercalate " -> " (map show sizes)

      layerLine k (s, l) srcOff dstOff =
        "LayerDesc { ldIn = " ++ show (qIn l) ++ ", ldOut = " ++ show (qOut l)
          ++ ", ldSrc = " ++ show srcOff ++ ", ldDst = " ++ show dstOff
          ++ ", ldAct = " ++ engineAct (qAct l) ++ ", ldWShift = " ++ show s ++ " }"
          ++ "  -- layer " ++ show (k :: Int) ++ ": " ++ show (qIn l) ++ " -> "
          ++ show (qOut l) ++ ", " ++ actComment (qAct l)
      layerTable =
        intercalate "\n  :> " (zipWith4' layerLine [1 ..] (zip shifts layers) srcOffs dstOffs) ++ "\n  :> Nil"

      wRomDef
        | split > 0 =
            "-- Two-stage ROM: " ++ show splitK ++ " columns of " ++ show (2 ^ split :: Int)
              ++ " words (word a in column a div " ++ show (2 ^ split :: Int) ++ ", row a mod "
              ++ show (2 ^ split :: Int) ++ ").\n"
              ++ "weights :: HiddenClockResetEnable NNDom => RomCols NNDom " ++ show split ++ " "
              ++ show splitK ++ " " ++ show (wb * lanes) ++ "\n"
              ++ "weights = $(loadBlobWCols " ++ show lanes ++ " " ++ show wb ++ " " ++ show split
              ++ " \"NNCore.weights\")\n\n"
              ++ "-- | Address register of one ROM column, a separate component (one per\n"
              ++ "-- column; on the ASIC hw/asic/rtl/sb_rom_areg.v, which synthesis cannot merge).\n"
              ++ "{-# ANN romAReg\n"
              ++ "  (Synthesize\n"
              ++ "    { t_name   = \"nn_rom_areg\"\n"
              ++ "    , t_inputs = [ PortName \"clk\", PortName \"col\", PortName \"d\" ]\n"
              ++ "    , t_output = PortName \"q\"\n"
              ++ "    }) #-}\n"
              ++ "romAReg :: ARegFn NNDom " ++ show split ++ "\n"
              ++ "romAReg = aRegDelay\n"
              ++ "{-# OPAQUE romAReg #-}"
        | inline =
            "weights :: MemBlob " ++ show (length wWords) ++ " " ++ show (wb * lanes) ++ "\n"
              ++ "weights = $(memBlobTH Nothing ([\n    "
              ++ intercalate ",\n    " ["0x" ++ showHex (packWord w) "" | w <- wWords]
              ++ "\n  ] :: [BitVector " ++ show (wb * lanes) ++ "]))"
        | otherwise =
            "weights :: MemBlob " ++ show (length wWords) ++ " " ++ show (wb * lanes) ++ "\n"
              ++ "weights = $(loadBlobW " ++ show lanes ++ " " ++ show wb ++ " \"NNCore.weights\")"

      romDef name n vals file
        | inline =
            name ++ " :: MemBlob " ++ show n ++ " 16\n"
              ++ name ++ " = $(memBlobTH Nothing ([\n    "
              ++ intercalate ",\n    " (map (intercalate ", " . map show) (chunks 16 vals))
              ++ "\n  ] :: [Signed 16]))"
        | otherwise =
            name ++ " :: MemBlob " ++ show n ++ " 16\n"
              ++ name ++ " = $(loadBlob " ++ show file ++ ")"

      src =
        unlines $
          [ "-- GENERATED by nn-train from dataset '" ++ giDataset info ++ "'. Do not edit."
          , "-- Output of SiliconBrain: use it under terms of your choice"
          , "-- (SiliconBrain Output Exception)."
          , "--"
          , "-- Architecture : " ++ archStr
          , "-- Number format: " ++ fmtName ++ " (signed 16 bit, " ++ show f ++ " fractional bits)"
          , "-- Parameters   : " ++ show (length allW) ++ " weights, " ++ show (length allB) ++ " biases"
          , "-- Weights      : " ++ show wb ++ " bit stored, shift per layer " ++ unwords (map show shifts)
          , "-- MAC lanes    : " ++ show lanes ++ " (" ++ show (expectedCycles lanes layers) ++ " cycles per inference)"
          , "-- Accuracy     : " ++ maybe "n/a" showPct (giAccuracy info) ++ " (quantized, test set)"
          , "-- Network hash : " ++ hex32 h
          , "{-# LANGUAGE DataKinds #-}"
          , "{-# LANGUAGE NoImplicitPrelude #-}"
          , "{-# LANGUAGE TemplateHaskell #-}"
          , "{-# OPTIONS_GHC -fplugin GHC.TypeLits.Normalise #-}"
          , "{-# OPTIONS_GHC -fplugin GHC.TypeLits.KnownNat.Solver #-}"
          , "{-# OPTIONS_GHC -fplugin GHC.TypeLits.Extra.Solver #-}"
          , "{-# OPTIONS_GHC -Wno-missing-signatures #-}"
          , "module NNCore where"
          , ""
          , "import Clash.Prelude"
          , "import NN.Engine"
          , ""
          , "-- | Activation memory: every hidden layer (in this order)."
          , "type ActMemSize = " ++ show actMem
          , ""
          , "-- | Rows per input bank: 2 buffers x ceil(inputs / 2)."
          , "type InBankSize = " ++ show (2 * ((nIn + 1) `div` 2))
          , ""
          , "-- | Output memory: 2 buffers x outputs."
          , "type OutMemSize = " ++ show (2 * nOut)
          , ""
          , "-- | Parallel MAC lanes (neurons computed at once)."
          , "type Lanes = " ++ show lanes
          , ""
          , "netInfo :: NetInfo"
          , "netInfo = NetInfo"
          , "  { niHash    = " ++ hex32 h
          , "  , niFrac    = " ++ show f
          , "  , niInputs  = " ++ show nIn
          , "  , niOutputs = " ++ show nOut
          , "  , niLayers  = " ++ show (length layers)
          , "  , niOutBase = " ++ show (last offsets - nOut)
          , "  }"
          , ""
          , "-- | The injected network layers (sources/destinations are activation"
          , "-- memory offsets; weights/biases are consumed sequentially from the ROMs)."
          , "layers :: Vec " ++ show (length layers) ++ " LayerDesc"
          , "layers ="
          , "     " ++ layerTable
          , ""
          , "-- | Weights: per layer, per group of Lanes neurons, per input one word"
          , "-- with one stored weight per lane (lane 0 = most significant)."
          , "type WeightBits = " ++ show wb
          , ""
          , wRomDef
          , ""
          , "-- | Biases, layers concatenated."
          , romDef "biases" (length allB) allB "NNCore.biases"
          , ""
          , "-- | One input bank (even or odd inputs of both buffers)."
          ]
          ++ ( if giSramBanks info
                 then
                   [ "{-# ANN inBank"
                   , "  (Synthesize"
                   , "    { t_name   = \"nn_in_bank\""
                   , "    , t_inputs = [ PortName \"clk\", PortName \"rd_row\", PortName \"wr_en\""
                   , "                 , PortName \"wr_row\", PortName \"wr_data\" ]"
                   , "    , t_output = PortName \"rd_data\""
                   , "    }) #-}"
                   ]
                 else []
             )
          ++ [ "inBank :: InBank NNDom"
          , "inBank = inBankRam (SNat :: SNat InBankSize)"
          ]
          ++ ["{-# OPAQUE inBank #-}" | giSramBanks info]
          ++ [ ""
          , "core"
          , "  :: HiddenClockResetEnable NNDom"
          , "  => Signal NNDom (BitVector 12) -> Signal NNDom Bit -> Signal NNDom Bit"
          , "  -> Signal NNDom (BitVector 32) -> Signal NNDom (BitVector 32)"
          , "core = nnCore netInfo layers (SNat :: SNat ActMemSize) (SNat :: SNat InBankSize)"
          , "         (SNat :: SNat OutMemSize) (SNat :: SNat Lanes) (SNat :: SNat WeightBits) inBank "
              ++ (if split > 0 then "(romSplit (SNat :: SNat " ++ show split ++ ") romAReg weights)" else "(romFlat weights)")
              ++ " biases"
          , ""
          , "{-# ANN topEntity"
          , "  (Synthesize"
          , "    { t_name   = \"nn_core\""
          , "    , t_inputs = [ PortName \"clk\", PortName \"reset\""
          , "                 , PortName \"avs_address\", PortName \"avs_read\""
          , "                 , PortName \"avs_write\", PortName \"avs_writedata\" ]"
          , "    , t_output = PortName \"avs_readdata\""
          , "    }) #-}"
          , "topEntity"
          , "  :: Clock NNDom -> Reset NNDom"
          , "  -> Signal NNDom (BitVector 12) -> Signal NNDom Bit -> Signal NNDom Bit"
          , "  -> Signal NNDom (BitVector 32) -> Signal NNDom (BitVector 32)"
          , "topEntity clk rst = withClockResetEnable clk rst enableGen core"
          , "{-# OPAQUE topEntity #-}"
          ]
  writeFile (dir </> "NNCore.hs") src
  let sideW = dir </> "NNCore.weights"
      sideB = dir </> "NNCore.biases"
  if inline
    then mapM_ removeIfExists [sideW, sideB]
    else do
      writeFile sideW (unlines (map (unwords . map show) wWords))
      writeFile sideB (unlines (map show allB))

  -- Quantized network for the C mock backend.
  writeFile (dir </> "network.qnet") $
    unlines $
      [ "qnet 1"
      , "# dataset " ++ giDataset info ++ ", " ++ archStr ++ ", " ++ fmtName
          ++ (if wb < dataWidth then ", weights " ++ show wb ++ " bit << " ++ unwords (map show shifts) else "")
      , "frac " ++ show f
      , "hash " ++ hex32 h
      , "lanes " ++ show lanes
      , "layers " ++ show (length layers)
      ]
        ++ concat
          [ ("layer " ++ show (qIn l) ++ " " ++ show (qOut l) ++ " " ++ actName (qAct l))
              : map (unwords . map show) (chunks (qIn l) (U.toList (qW l)))
              ++ [unwords (map show (U.toList (qB l)))]
          | l <- layers
          ]

  writeGolden dir lanes q layers (giGolden info)
  where
    zipWith4' g as bs cs ds = [g a b c d | (a, b, c, d) <- zip4' as bs cs ds]
    zip4' (a : as) (b : bs) (c : cs) (d : ds) = (a, b, c, d) : zip4' as bs cs ds
    zip4' _ _ _ _ = []
    removeIfExists p = doesFileExist p >>= \e -> if e then removeFile p else pure ()
    showPct x = show (fromIntegral (round (x * 1000) :: Int) / 10 :: Double) ++ "%"

-- | Golden vectors: exact expected outputs of the hardware.
writeGolden :: FilePath -> Int -> QFormat -> [QLayer] -> [U.Vector Int] -> IO ()
writeGolden dir lanes q@(QFormat f) layers xs =
  writeFile (dir </> "golden.txt") $
    unlines $
      [ "# SiliconBrain golden vectors (raw Q" ++ show (dataWidth - f) ++ "." ++ show f ++ " integers)"
      , "frac " ++ show f
      , "hash " ++ hex32 (netHash q layers)
      , "inputs " ++ show (qIn (head layers))
      , "outputs " ++ show (qOut (last layers))
      , "lanes " ++ show lanes
      , "cycles " ++ show (expectedCycles lanes layers)
      , "vectors " ++ show (length xs)
      ]
        ++ concat
          [ [ "in " ++ unwords (map show (U.toList x))
            , "out " ++ unwords (map show (U.toList y)) ++ " argmax " ++ show (firstMax y)
            ]
          | x <- xs
          , let y = goldenForward q layers x
          ]

-- | Parse a network.qnet written by 'writeGenerated' (the lanes line, if
-- any, describes the generated core and is ignored here).
readQNet :: FilePath -> IO (QFormat, [QLayer])
readQNet path = do
  ls <- filter (\l -> not (null l) && head l /= "#") . map words . lines <$> readFile path
  let frac = head [read v | ["frac", v] <- ls]
      go (["layer", i, o, act] : rest) =
        let (nIn, nOut) = (read i, read o)
            (rows, b : rest') = splitAt nOut rest
            ints = U.fromList . map read
         in QLayer nIn nOut (fromMaybe Linear (actFromName act)) (ints (concat rows)) (ints b) : go rest'
      go (_ : rest) = go rest
      go [] = []
      layers = go ls
      unknown = [a | ["layer", _, _, a] <- ls, actFromName a == Nothing]
  unless (null unknown) $
    ioError (userError (path ++ ": unknown activation(s) " ++ unwords unknown ++ " (known: " ++ knownActs ++ ")"))
  if null layers then ioError (userError (path ++ ": no layers")) else pure (QFormat frac, layers)

-- | Constructor of NN.Engine.Activation for an activation.
engineAct :: Act -> String
engineAct Linear = "ActLinear"
engineAct ReLU = "ActReLU"
engineAct (LeakyReLU k) = "(ActLeakyReLU " ++ show k ++ ")"

-- | Comment in the generated layer table.
actComment :: Act -> String
actComment Linear = "linear"
actComment ReLU = "ReLU"
actComment (LeakyReLU k) = "LeakyReLU 1/" ++ show (2 ^ k :: Int)

-- | Index of the first maximum (the hardware ARGMAX register semantics).
firstMax :: U.Vector Int -> Int
firstMax v = U.ifoldl' (\best i x -> if x > v U.! best then i else best) 0 v

chunks :: Int -> [a] -> [[a]]
chunks _ [] = []
chunks n xs = let (a, b) = splitAt n xs in a : chunks n b
