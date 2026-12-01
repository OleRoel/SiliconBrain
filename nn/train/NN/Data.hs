-- SPDX-FileCopyrightText: 2026 Ole Roel
-- SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-siliconbrain-output-exception
-- | Datasets: the four-switch POC and MNIST (via DuckDB).
module NN.Data
  ( Task (..)
  , Sample
  , Dataset (..)
  , switchDataset
  , loadMnist
  , duckdbQuery
  ) where

import Control.Exception (evaluate)
import Control.DeepSeq (force)
import qualified Data.ByteString.Char8 as B
import qualified Data.Vector.Unboxed as U
import System.Exit (ExitCode (..))
import System.IO (hClose)
import System.Process

-- | Classification uses softmax + cross-entropy (label = argmax of the
-- target), regression uses mean squared error.
data Task = Classification | Regression
  deriving (Eq, Show)

-- | (input, target)
type Sample = (U.Vector Double, U.Vector Double)

data Dataset = Dataset
  { dsName  :: String
  , dsTask  :: Task
  , dsTrain :: [Sample]
  , dsTest  :: [Sample]
  }

-- | SW0..SW3 -> (SW0 or SW2, SW1 or SW3), as in SmallBrainWithReplit.
switchDataset :: Dataset
switchDataset = Dataset "switch" Regression samples samples
  where
    samples =
      [ (U.fromList [a, b, c, d], U.fromList [max a c, max b d])
      | a <- [0, 1], b <- [0, 1], c <- [0, 1], d <- [0, 1]
      ]

-- | Run a DuckDB query and return its output (list mode, no header).
duckdbQuery :: String -> IO B.ByteString
duckdbQuery q = do
  (_, Just hout, _, ph) <-
    createProcess
      (proc "duckdb" ["-list", "-noheader", "-separator", "|", "-c", q])
        {std_out = CreatePipe}
  out <- B.hGetContents hout
  _ <- evaluate (B.length out)
  hClose hout
  code <- waitForProcess ph
  case code of
    ExitSuccess -> pure out
    ExitFailure c -> ioError (userError ("duckdb failed (exit " ++ show c ++ ") for: " ++ q))

-- | Load an MNIST table with columns @label INT, pixels FLOAT[]@ (the
-- Parquet files produced by the project's data/Makefile) or a raw
-- @label,p0..p783@ CSV (pixels 0..255, normalised here like
-- convert_parquet.sql: x / 252.45 + 0.01).
--
-- DuckDB does the reading, optional sampling and scaling; pixels are sent as
-- integers in micro-units so the Haskell side only parses integers.
loadMnist :: FilePath -> Maybe Int -> IO [Sample]
loadMnist path limit = do
  let isCsv = reverse (take 4 (reverse path)) == ".csv"
      source
        | isCsv =
            "SELECT column000 AS label, list_transform([" ++ cols ++ "], "
              ++ "lambda x: x / 252.45 + 0.01) AS pixels "
              ++ "FROM read_csv('" ++ path ++ "', header = false, names = ["
              ++ names ++ "])"
        | otherwise = "SELECT label, pixels FROM '" ++ path ++ "'"
      cols = commaList ["column" ++ pad3 i | i <- [1 .. 784 :: Int]]
      names = commaList ["'column" ++ pad3 i ++ "'" | i <- [0 .. 784 :: Int]]
      pad3 i = let s = show i in replicate (3 - length s) '0' ++ s
      lim = maybe "" (\n -> " LIMIT " ++ show n) limit
      q =
        "SELECT label, array_to_string(list_transform(pixels, "
          ++ "lambda x: round(x * 1000000)::INTEGER), ',') FROM ("
          ++ source ++ ")" ++ lim
  out <- duckdbQuery q
  evaluate (force (map parseRow (filter (not . B.null) (B.lines out))))
  where
    commaList = foldr1 (\a b -> a ++ "," ++ b)

parseRow :: B.ByteString -> Sample
parseRow line =
  case B.split '|' line of
    [l, ps] ->
      let label = readI l
          pixels = U.fromList [fromIntegral (readI p) / 1e6 | p <- B.split ',' ps]
       in (pixels, U.generate 10 (\i -> if i == label then 1 else 0))
    _ -> error ("unexpected DuckDB row: " ++ B.unpack (B.take 60 line))
  where
    readI s = maybe (error ("bad integer: " ++ B.unpack s)) fst (B.readInt s)
