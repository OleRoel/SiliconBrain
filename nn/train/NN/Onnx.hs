-- SPDX-FileCopyrightText: 2026 Ole Roel
-- SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-siliconbrain-output-exception
-- | Import a trained network from an ONNX file (dense MLPs for now).
--
-- The ONNX protobuf is read with the small wire-format decoder below (no
-- protoc / proto-lens needed). The graph must be a chain from its single
-- input to its single output; it becomes a float 'Network', which then goes
-- through the same quantization and code generation as a network trained by
-- nn-train.
--
-- Supported operators (default domain), everything else is rejected:
--
--   Gemm (transA = 0), MatMul [+ Add]   dense layer (weights/bias constant)
--   Relu after a dense layer            ReLU layer
--   LeakyRelu, alpha = 2^-k (k 1..15)   LeakyReLU layer (negative x >> k)
--   Flatten (axis 1), Reshape [n, k]    nothing (rewiring)
--   Identity, Dropout                   nothing (inference)
--   Softmax, LogSoftmax as last node    dropped (argmax unchanged)
--
-- Constants are initializers or Constant nodes, float/double (int32/int64
-- for Reshape shapes), stored inside the file.
module NN.Onnx
  ( OnnxInfo (..)
  , importOnnx
  , parseOnnx
  ) where

import Control.Monad (foldM, unless, when)
import Data.Bifunctor (first)
import Data.Bits (shiftL, shiftR, testBit, (.&.), (.|.))
import qualified Data.ByteString as B
import qualified Data.ByteString.Char8 as BC
import Data.Int (Int32, Int64)
import Data.List (intercalate)
import qualified Data.Map.Strict as M
import Data.Maybe (fromMaybe)
import qualified Data.Vector.Unboxed as U
import Data.Word (Word32, Word64)
import GHC.Float (castWord32ToFloat, castWord64ToDouble, float2Double)

import NN.Network

data OnnxInfo = OnnxInfo
  { oiProducer :: String
  , oiOpset    :: Int
  , oiOps      :: [String] -- ^ operators of the chain, input to output
  , oiMeta     :: [(String, String)] -- ^ metadata_props
  , oiNotes    :: [String] -- ^ things the import changed or ignored
  }

importOnnx :: FilePath -> IO (Network, OnnxInfo)
importOnnx path = do
  bs <- B.readFile path
  either (\e -> ioError (userError (path ++ ": " ++ e))) pure (parseOnnx bs)

-- ---------------------------------------------------------------------------
-- Protobuf wire format
-- ---------------------------------------------------------------------------

data Wire = WVarint !Word64 | WFixed64 !Word64 | WBytes !B.ByteString | WFixed32 !Word32

-- | (field number, value) in file order; repeated fields appear repeatedly.
type Msg = [(Int, Wire)]

decodeMsg :: B.ByteString -> Either String Msg
decodeMsg bs
  | B.null bs = Right []
  | otherwise = do
      (key, r1) <- varint bs
      (v, r2) <- case key .&. 7 of
        0 -> first WVarint <$> varint r1
        1 -> fixed 8 (WFixed64 . leWord) r1
        2 -> do
          (n, r) <- varint r1
          let n' = fromIntegral n
          when (B.length r < n') (Left "truncated protobuf field")
          Right (WBytes (B.take n' r), B.drop n' r)
        5 -> fixed 4 (WFixed32 . fromIntegral . leWord) r1
        t -> Left ("unsupported protobuf wire type " ++ show t)
      ((fromIntegral (key `shiftR` 3), v) :) <$> decodeMsg r2
  where
    fixed n con r
      | B.length r < n = Left "truncated protobuf field"
      | otherwise = Right (con (B.take n r), B.drop n r)

varint :: B.ByteString -> Either String (Word64, B.ByteString)
varint = go 0 0
  where
    go !acc !sh bs = case B.uncons bs of
      Nothing -> Left "truncated varint"
      Just (b, r)
        | sh > 63 -> Left "varint too long"
        | otherwise ->
            let acc' = acc .|. (fromIntegral (b .&. 0x7f) `shiftL` sh)
             in if testBit b 7 then go acc' (sh + 7) r else Right (acc', r)

varints :: B.ByteString -> Either String [Word64]
varints b
  | B.null b = Right []
  | otherwise = do
      (v, r) <- varint b
      (v :) <$> varints r

-- | Little-endian unsigned integer from the given bytes.
leWord :: B.ByteString -> Word64
leWord = B.foldr (\b acc -> (acc `shiftL` 8) .|. fromIntegral b) 0

leWords :: Int -> B.ByteString -> [Word64]
leWords n b
  | B.length b < n = []
  | otherwise = leWord (B.take n b) : leWords n (B.drop n b)

toInt :: Word64 -> Int
toInt w = fromIntegral (fromIntegral w :: Int64)

f32 :: Word64 -> Double
f32 = float2Double . castWord32ToFloat . fromIntegral

f64 :: Word64 -> Double
f64 = castWord64ToDouble

bytesOf :: Int -> Msg -> [B.ByteString]
bytesOf n m = [b | (k, WBytes b) <- m, k == n]

msgsOf :: Int -> Msg -> Either String [Msg]
msgsOf n = mapM decodeMsg . bytesOf n

strOf :: Int -> Msg -> String
strOf n m = case bytesOf n m of
  [] -> ""
  bs -> BC.unpack (last bs)

intOf :: Int -> Int -> Msg -> Int
intOf n d m = case [v | (k, WVarint v) <- m, k == n] of
  [] -> d
  vs -> toInt (last vs)

-- | Repeated integer field, packed or not.
intsOf :: Int -> Msg -> Either String [Int]
intsOf n m = concat <$> mapM one [v | (k, v) <- m, k == n]
  where
    one (WVarint v) = Right [toInt v]
    one (WBytes b) = map toInt <$> varints b
    one _ = Left ("protobuf field " ++ show n ++ ": expected integers")

-- | Repeated float (4 bytes) or double (8 bytes) field, packed or not.
realsOf :: Int -> Int -> Msg -> Either String [Double]
realsOf size n m = concat <$> mapM one [v | (k, v) <- m, k == n]
  where
    conv = if size == 4 then f32 else f64
    one (WFixed32 w) | size == 4 = Right [f32 (fromIntegral w)]
    one (WFixed64 w) | size == 8 = Right [f64 w]
    one (WBytes b) = Right (map conv (leWords size b))
    one _ = Left ("protobuf field " ++ show n ++ ": expected reals")

-- ---------------------------------------------------------------------------
-- ONNX messages (field numbers from onnx/onnx.proto)
-- ---------------------------------------------------------------------------

data Tensor = Tensor {tDims :: [Int], tVals :: U.Vector Double}

data Attr = AInt Int | AFloat Double | AInts [Int] | AFloats [Double] | AStr String | ATensor Tensor | AOther

data Node = Node
  { nOp     :: String
  , nDomain :: String
  , nName   :: String
  , nIns    :: [String]
  , nOuts   :: [String]
  , nAttrs  :: [(String, Attr)]
  }

-- TensorProto: dims 1, data_type 2, float_data 4, int32_data 5,
-- int64_data 7, name 8, raw_data 9, double_data 10, data_location 14.
decodeTensor :: Msg -> Either String Tensor
decodeTensor m = do
  dims <- intsOf 1 m
  let ctx = "tensor '" ++ strOf 8 m ++ "'"
      dtype = intOf 2 0 m
  when (intOf 14 0 m == 1) $
    Left (ctx ++ ": external data is not supported (export with external_data=False)")
  vals <- case (dtype, bytesOf 9 m) of
    (1, r : _) -> Right (map f32 (leWords 4 r))
    (11, r : _) -> Right (map f64 (leWords 8 r))
    (6, r : _) -> Right [fromIntegral (fromIntegral w :: Int32) | w <- leWords 4 r]
    (7, r : _) -> Right (map (fromIntegral . toInt) (leWords 8 r))
    (1, []) -> realsOf 4 4 m
    (11, []) -> realsOf 8 10 m
    (6, []) -> map fromIntegral <$> intsOf 5 m
    (7, []) -> map fromIntegral <$> intsOf 7 m
    _ -> Left (ctx ++ ": data type " ++ show dtype ++ " not supported (float, double, int32, int64)")
  unless (length vals == product dims) $
    Left (ctx ++ ": " ++ show (length vals) ++ " values for shape " ++ show dims)
  Right (Tensor dims (U.fromList vals))

-- AttributeProto: name 1, f 2, i 3, s 4, t 5, floats 7, ints 8, type 20.
decodeAttr :: Msg -> Either String (String, Attr)
decodeAttr m = do
  a <- case intOf 20 0 m of
    1 -> Right (AFloat (case [w | (2, WFixed32 w) <- m] of [] -> 0; ws -> f32 (fromIntegral (last ws))))
    2 -> Right (AInt (intOf 3 0 m))
    3 -> Right (AStr (strOf 4 m))
    4 -> case bytesOf 5 m of
      [] -> Left ("attribute '" ++ strOf 1 m ++ "': no tensor")
      bs -> ATensor <$> (decodeMsg (last bs) >>= decodeTensor)
    6 -> AFloats <$> realsOf 4 7 m
    7 -> AInts <$> intsOf 8 m
    _ -> Right AOther
  Right (strOf 1 m, a)

-- NodeProto: input 1, output 2, name 3, op_type 4, attribute 5, domain 7.
decodeNode :: Msg -> Either String Node
decodeNode m = do
  attrs <- msgsOf 5 m >>= mapM decodeAttr
  Right
    Node
      { nOp = strOf 4 m
      , nDomain = strOf 7 m
      , nName = strOf 3 m
      , nIns = map BC.unpack (bytesOf 1 m)
      , nOuts = map BC.unpack (bytesOf 2 m)
      , nAttrs = attrs
      }

-- | ValueInfoProto (name 1, type 2) -> name and shape, if given
-- (TypeProto.tensor_type 1 -> shape 2 -> dim 1 -> dim_value 1).
decodeValueInfo :: Msg -> Either String (String, Maybe [Maybe Int])
decodeValueInfo m = do
  shape <- firstMsg 2 m `andThen` firstMsg 1 `andThen` firstMsg 2
  dims <- maybe (Right Nothing) (fmap (Just . map dimOf) . msgsOf 1) shape
  Right (strOf 1 m, dims)
  where
    firstMsg n x = (\ms -> case ms of [] -> Nothing; y : _ -> Just y) <$> msgsOf n x
    andThen e k = e >>= maybe (Right Nothing) k
    dimOf d = case [v | (1, WVarint v) <- d] of
      [] -> Nothing
      vs -> Just (toInt (last vs))

-- ---------------------------------------------------------------------------
-- Graph -> Network
-- ---------------------------------------------------------------------------

-- | ModelProto: producer_name 2, producer_version 3, graph 7, opset_import 8,
-- metadata_props 14. GraphProto: node 1, initializer 5, input 11, output 12,
-- sparse_initializer 15.
parseOnnx :: B.ByteString -> Either String (Network, OnnxInfo)
parseOnnx bs = do
  model <- decodeMsg bs
  graph <- msgsOf 7 model >>= \gs -> case gs of
    [g] -> Right g
    _ -> Left "expected exactly one graph (is this an ONNX model file?)"
  opsets <- map (\o -> (strOf 1 o, intOf 2 0 o)) <$> msgsOf 8 model
  meta <- map (\p -> (strOf 1 p, strOf 2 p)) <$> msgsOf 14 model
  nodes <- msgsOf 1 graph >>= mapM decodeNode
  inits <- msgsOf 5 graph >>= mapM (\t -> (,) (strOf 8 t) <$> decodeTensor t)
  inputs <- msgsOf 11 graph >>= mapM decodeValueInfo
  outputs <- msgsOf 12 graph >>= mapM decodeValueInfo
  unless (null (bytesOf 15 graph)) $ Left "sparse initializers are not supported"
  let opset = fromMaybe 0 (lookup "" opsets `orElse` lookup "ai.onnx" opsets)
      orElse a b = maybe b Just a
      (constNodes, compute) = (filter isConst nodes, filter (not . isConst) nodes)
      isConst n = nOp n == "Constant"
  constVals <- mapM (\n -> (,) (outOf n) <$> constValue n) constNodes
  let consts = M.fromList (inits ++ constVals)
  (inName, inShape) <- case [i | i@(n, _) <- inputs, not (M.member n consts)] of
    [i] -> Right i
    is -> Left ("expected one graph input, found " ++ show (length is))
  outName <- case outputs of
    [(o, _)] -> Right o
    os -> Left ("expected one graph output, found " ++ show (length os))
  chain <- walk compute outName inName
  unless (length chain == length compute) $
    Left ("nodes off the input -> output chain: " ++ intercalate ", " [describe n | n <- compute, nName n `notElem` map nName chain])
  let rank = maybe 2 length inShape
      feat = case inShape of
        Just [Just n] -> Just n
        Just (_ : ds) | all (/= Nothing) ds, not (null ds) -> Just (product [d | Just d <- ds])
        _ -> Nothing
      st0 = St rank feat [] False []
      lastIx = length chain - 1
  St _ _ layers _ notes <- foldM (step consts) st0 (zip3 [0 ..] (inName : map outOf chain) (map (\n -> (n, lastIx)) chain))
  when (null layers) $ Left "the graph has no dense layer"
  Right
    ( reverse layers
    , OnnxInfo
        { oiProducer = unwords (filter (not . null) [strOf 2 model, strOf 3 model])
        , oiOpset = opset
        , oiOps = map nOp chain
        , oiMeta = meta
        , oiNotes = reverse notes
        }
    )

-- | First output (the walk ensures chain nodes have one).
outOf :: Node -> String
outOf n = case nOuts n of
  o : _ -> o
  [] -> ""

describe :: Node -> String
describe n = nOp n ++ (if null (nName n) then "" else " '" ++ nName n ++ "'")

constValue :: Node -> Either String Tensor
constValue n = case nAttrs n of
  [("value", ATensor t)] -> Right t
  [("value_float", AFloat x)] -> Right (Tensor [] (U.singleton x))
  [("value_floats", AFloats xs)] -> Right (Tensor [length xs] (U.fromList xs))
  [("value_int", AInt x)] -> Right (Tensor [] (U.singleton (fromIntegral x)))
  [("value_ints", AInts xs)] -> Right (Tensor [length xs] (U.fromList (map fromIntegral xs)))
  _ -> Left (describe n ++ ": unsupported Constant form")

-- | The nodes from the input value to the output value, in order.
walk :: [Node] -> String -> String -> Either String [Node]
walk compute outName = go
  where
    go cur
      | cur == outName = Right []
      | otherwise = case [n | n <- compute, cur `elem` nIns n] of
          [n] -> case nOuts n of
            o : _ | not (null o) -> (n :) <$> go o
            _ -> Left (describe n ++ ": no output")
          [] -> Left ("value '" ++ cur ++ "' does not reach the graph output '" ++ outName ++ "'")
          ns -> Left ("value '" ++ cur ++ "' feeds " ++ show (length ns) ++ " nodes; only chains are supported")

-- | Translation state: rank of the current value (2 = [batch, features]),
-- its feature count if known, finished layers (last first), whether the last
-- node was a dense layer (an Add may still go into its bias), notes.
data St = St !Int !(Maybe Int) [Layer] !Bool [String]

step :: M.Map String Tensor -> St -> (Int, String, (Node, Int)) -> Either String St
step consts st@(St rank feat layers lastDense notes) (ix, cur, (n, lastIx)) = do
  unless (nDomain n `elem` ["", "ai.onnx"]) $ Left (describe n ++ ": domain '" ++ nDomain n ++ "' not supported")
  unless (cur `elem` take 1 (nIns n) || nOp n == "Add") $
    Left (describe n ++ ": the data must be the first input")
  case nOp n of
    "Gemm" -> do
      when (attrI "transA" 0 /= 0) $ Left (describe n ++ ": transA = 1 not supported")
      b <- constIn 1
      (nIn, nOut, w) <- case tDims b of
        [r, c]
          | attrI "transB" 0 /= 0 -> Right (c, r, tVals b)
          | otherwise -> Right (r, c, transposeVals r c (tVals b))
        ds -> Left (describe n ++ ": weight shape " ++ show ds ++ " is not 2-D")
      bias <- case drop 2 (nIns n) of
        c : _ | not (null c) -> constIn 2 >>= broadcast nOut >>= Right . U.map (* attrF "beta" 1)
        _ -> Right (U.replicate nOut 0)
      dense nIn nOut (U.map (* attrF "alpha" 1) w) bias
    "MatMul" -> do
      b <- constIn 1
      case tDims b of
        [r, c] -> dense r c (transposeVals r c (tVals b)) (U.replicate c 0)
        ds -> Left (describe n ++ ": weight shape " ++ show ds ++ " is not 2-D")
    "Add" -> do
      other <- case filter (/= cur) (nIns n) of
        [o] | length (nIns n) == 2 -> Right o
        _ -> Left (describe n ++ ": expected the data plus one constant")
      t <- maybe (Left (describe n ++ ": '" ++ other ++ "' is not a constant")) Right (M.lookup other consts)
      case layers of
        l : ls | lastDense -> do
          v <- broadcast (lOut l) t
          Right (St rank feat (l {lB = U.zipWith (+) (lB l) v} : ls) True notes)
        _ -> Left (describe n ++ ": Add is only supported as the bias of a dense layer")
    "Relu" -> case layers of
      l : _ | not lastDense, lAct l == ReLU -> Right st -- Relu after Relu
      _ -> afterDense ReLU
    "LeakyRelu" -> do
      let alpha = attrF "alpha" 0.01
      case [k | k <- [1 .. 15], alpha == 1 / 2 ^ k] of
        [k] -> afterDense (LeakyReLU k)
        _ -> Left (describe n ++ ": alpha = " ++ show alpha ++ " is not 2^-k (k = 1..15); the core shifts negative values right, train with e.g. negative_slope = 0.125")
    "Flatten"
      | attrI "axis" 1 == 1 -> Right (St 2 feat layers False notes)
      | otherwise -> Left (describe n ++ ": only axis = 1 is supported")
    "Reshape" -> do
      shape <- map round . U.toList . tVals <$> constIn 1
      case shape :: [Int] of
        [a, k] | a `elem` [-1, 0, 1], k == -1 || Just k == feat -> Right (St 2 feat layers False notes)
        _ -> Left (describe n ++ ": only a reshape to [batch, features] is supported, not " ++ show shape)
    "Identity" -> Right (St rank feat layers lastDense notes)
    "Dropout" -> Right (St rank feat layers lastDense notes)
    op
      | op `elem` ["Softmax", "LogSoftmax"] ->
          if ix == lastIx
            then Right (St rank feat layers False (("dropped " ++ describe n ++ " at the output (argmax unchanged; the core returns logits)") : notes))
            else Left (describe n ++ ": only supported as the last node")
      | otherwise ->
          Left (describe n ++ ": operator not supported (supported: Gemm, MatMul, Add, Relu, LeakyRelu with alpha 2^-k, Flatten, Reshape, Identity, Dropout, final Softmax/LogSoftmax)")
  where
    afterDense act = case layers of
      l : ls | lastDense -> Right (St rank feat (l {lAct = act} : ls) False notes)
      _ -> Left (describe n ++ ": an activation is only supported directly after a dense layer")
    attrI k d = case lookup k (nAttrs n) of Just (AInt v) -> v; _ -> d
    attrF k d = case lookup k (nAttrs n) of Just (AFloat v) -> v; _ -> d
    constIn i = case drop i (nIns n) of
      name : _ | not (null name) ->
        maybe (Left (describe n ++ ": input '" ++ name ++ "' is not a constant (only constant weights are supported)")) Right (M.lookup name consts)
      _ -> Left (describe n ++ ": missing input " ++ show i)
    broadcast k t = case tDims t of
      ds | product ds == 1 -> Right (U.replicate k (U.head (tVals t)))
      [m] | m == k -> Right (tVals t)
      [1, m] | m == k -> Right (tVals t)
      ds -> Left (describe n ++ ": bias shape " ++ show ds ++ " does not fit " ++ show k ++ " outputs")
    dense nIn nOut w b = do
      when (rank /= 2) $ Left (describe n ++ ": dense layer on a rank-" ++ show rank ++ " value (Flatten first)")
      case feat of
        Just f | f /= nIn -> Left (describe n ++ ": " ++ show nIn ++ " inputs, but the value has " ++ show f ++ " features")
        _ -> Right ()
      Right (St 2 (Just nOut) (Layer nIn nOut Linear w b : layers) True notes)

-- | Row-major [r, c] -> row-major [c, r] (input-major MatMul weights to the
-- output-major order of 'Layer').
transposeVals :: Int -> Int -> U.Vector Double -> U.Vector Double
transposeVals r c v = U.generate (r * c) (\k -> let (o, i) = k `divMod` r in v U.! (i * c + o))
