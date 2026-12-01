-- SPDX-FileCopyrightText: 2026 Ole Roel
-- SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-siliconbrain-output-exception
{-# LANGUAGE DataKinds #-}
{-# LANGUAGE DeriveAnyClass #-}
{-# LANGUAGE DeriveGeneric #-}
{-# LANGUAGE FlexibleContexts #-}
{-# LANGUAGE KindSignatures #-}
{-# LANGUAGE NoImplicitPrelude #-}
{-# LANGUAGE ScopedTypeVariables #-}
{-# LANGUAGE TemplateHaskell #-}
{-# LANGUAGE TypeApplications #-}
{-# LANGUAGE TypeFamilies #-}
{-# LANGUAGE TypeOperators #-}
{-# OPTIONS_GHC -fplugin GHC.TypeLits.Normalise #-}
{-# OPTIONS_GHC -fplugin GHC.TypeLits.KnownNat.Solver #-}
{-# OPTIONS_GHC -fplugin GHC.TypeLits.Extra.Solver #-}
-- createDomain generates orphan instances and an unused helper.
{-# OPTIONS_GHC -Wno-orphans -Wno-unused-top-binds #-}

-- | Generic MLP accelerator with N parallel MAC lanes and an Avalon-MM slave
-- ("shared memory") interface. The network itself (layer table + ROM
-- contents) and N are injected by the generated module NNCore.hs.
--
-- Datapath: N lanes (one 16 x WB multiplier and one 48-bit accumulator each).
-- Weights are stored with WB bits (16 on the FPGA, 8 on the ASIC); the layer's
-- weight shift ldWShift restores the 16-bit value: w = stored << ldWShift.
-- A layer is processed in groups of N neurons: per cycle one activation x[i]
-- is broadcast to all lanes and one wide ROM word supplies the N weights
-- w[g*N+j][i]. Per group:
--   Run   in cycles   issue i = 0 .. in-1
--   Wait  2 cycles    the last MAC reaches the accumulators
--   Flush n cycles    write back the n = min(N, out - g*N) results, one per
--                     cycle (the accumulators rotate). The bias is added here,
--                     which is exact: acc = bias<<f + sum x*w as before.
--   Tail  2 cycles    the last write lands before anything reads it
-- => sum over layers of groups*(in+4) + out cycles (NN.CodeGen.expectedCycles).
--
-- MAC pipeline (cycle t = issue):
--   t   : read act[src+i] (layer 0: input buffer) and weight word[wPtr]
--   t+1 : operand registers  x, w_j (stored weights, no shift)
--   t+2 : acc_j = (first ? 0 : acc_j) + x * w_j
-- Write-back pipeline (cycle k = flush step):
--   k   : take acc_0 << ldWShift (then rotate), read bias[bPtr+k]
--   k+1 : result = activation (saturate ((acc + bias<<f) >> f))
--   k+2 : hidden: act[dst+o] = result; output layer: out buffer[o] = result,
--         argmax update
-- Results come out in neuron order, so ARGMAX keeps "first maximum".
-- Shifting the sum instead of every product is exact: |acc| < 2^41 fits the
-- 48-bit accumulator either way.
--
-- Weight ROM ('WRom'): either one ROM with read latency 1 ('romFlat', the
-- FPGA's block RAM), or a two-stage ROM ('romSplit': k column ROMs of 2^lo
-- rows, each with its own address register, then a k:1 mux, all registered)
-- for logic ROMs on an ASIC, where one deep, high-fanout address decode is
-- too slow. The engine gives that ROM the address two cycles early
-- (combinationally from the next state, possible because wPtr only counts up
-- during Run and is 0 while idle), so the data arrives in the same cycle
-- either way.
--
-- Double buffering (NNC4): inputs and outputs each have two buffers, so the
-- host can write image k+1 and read the results of image k while image k+1
-- or k is computing. Input writes always go to the FILL buffer. START (only
-- accepted while idle) computes on the FILL buffer, records it as BUF, and
-- toggles FILL. Results of a run land in output buffer BUF and stay there
-- until a later run on the same buffer, i.e. two STARTs later.
--
-- Avalon-MM slave: 32 bit, word addresses (12 bit = 16 KiB), readLatency 1.
--   byte 0x0000 ID         RO  0x4E4E4334 ("NNC4": double-buffered I/O)
--        0x0004 CTRL       WO  bit0 START (ignored while busy)
--        0x0008 STATUS     RO  bit0 BUSY, bit1 DONE, bit2 BUF (buffer of the
--                              current/last run), bit3 FILL (input write buffer)
--        0x000C NET_HASH   RO  hash of format + layers + parameters
--        0x0010 N_INPUTS   RO
--        0x0014 N_OUTPUTS  RO
--        0x0018 FORMAT     RO  [7:0] fractional bits, [15:8] data width, [23:16] layers,
--                              [31:24] MAC lanes
--        0x001C CYCLES     RO  busy cycles of the last completed inference
--        0x0020 ARGMAX0    RO  index of the first maximal output, buffer 0
--        0x0024 ARGMAX1    RO  same for buffer 1
--        0x0028 DONE_COUNT RO  number of completed inferences (wraps)
--        0x1000 + 4*i      RW  INPUT[i] of the FILL buffer (sign-extended 16 bit;
--                              reads only while idle)
--        0x2000 + 4*o      RO  OUTPUT[o] of buffer 0 (readable at any time)
--        0x2800 + 4*o      RO  OUTPUT[o] of buffer 1
--        0x3000 + 4*k      WO  INPUT[2k] = bits 15..0, INPUT[2k+1] = bits 31..16
-- Limits: at most 1024 inputs, 512 outputs, 255 lanes.
--
-- Memories (all simple dual-port: one read + one write port, which is what
-- Agilex 5 infers), sized to the network (no flop waste in an ASIC):
--   input  : 2 buffers x inputs, split into even/odd banks (2 x ceil(inputs/2)
--            rows each) so that a packed write stores both halves in one
--            cycle; written only by the bus, read by layer 0 (busy) or by the
--            bus (idle). Each bank is the 'InBank' argument of 'nnCore', so
--            the generated code can make it a separate HDL module (the ASIC
--            flow replaces that module with an SRAM macro).
--   act    : hidden-layer activations only, engine only
--   output : 2 buffers x outputs, written by the output layer, read by the bus
--   weights: ROM, N*WB bits wide; biases: ROM, 16 bits
module NN.Engine
  ( NNDom
  , NetInfo (..)
  , LayerDesc (..)
  , Activation (..)
  , nnCore
  , InBank
  , inBankRam
  , WRom (..)
  , romFlat
  , romSplit
  , ARegFn
  , aRegDelay
  , RomCols
  , loadBlob
  , loadBlobW
  , loadBlobWCols
  , MemBlob
  , memBlobTH
  ) where

import Clash.Prelude hiding (someNatVal)
import qualified Clash.Explicit.Prelude as E
import Data.Maybe (isJust)
import Data.Proxy (Proxy (..))
import GHC.TypeNats (SomeNat (..), someNatVal)
import Language.Haskell.TH (ExpQ, Loc (..), Q, location, runIO)
import Language.Haskell.TH.Syntax (addDependentFile)
import qualified Prelude as P
import System.FilePath (takeDirectory, (</>))

createDomain vSystem {vName = "NNDom", vPeriod = 10000, vResetKind = Synchronous}

-- | Static network properties, readable by the host.
data NetInfo = NetInfo
  { niHash    :: BitVector 32
  , niFrac    :: Index 16
  , niInputs  :: Unsigned 16
  , niOutputs :: Unsigned 16
  , niLayers  :: Unsigned 8
  , niOutBase :: Unsigned 16 -- ^ unused since NNC4 (outputs have their own buffers)
  }

-- | One dense layer: reads @ldIn@ activations at @ldSrc@, writes @ldOut@
-- results to @ldDst@ (offsets into the activation memory, which holds only
-- the hidden layers). Layer 0 reads the input buffer instead (its @ldSrc@ is
-- unused), the last layer writes the output buffer (its @ldDst@ is unused).
data LayerDesc = LayerDesc
  { ldIn   :: Unsigned 16
  , ldOut  :: Unsigned 16
  , ldSrc  :: Unsigned 16
  , ldDst  :: Unsigned 16
  , ldAct  :: Activation
  , ldWShift :: Index 16 -- ^ stored weight << ldWShift = 16-bit weight
  }
  deriving (Generic, NFDataX, Show)

-- | Activation of a layer, applied in the write-back stage after
-- saturation (bit-exact with NN.Fixed.activateQ). The write-back stage
-- handles one neuron per cycle for all lanes, so an activation is built once.
data Activation
  = ActLinear
  | ActReLU
  | ActLeakyReLU (Index 16) -- ^ negative x -> x >> k (slope 2^-k, floor)
  deriving (Generic, NFDataX, Eq, Show)

activation :: Activation -> Value -> Value
activation ActLinear x = x
activation ActReLU x = if x < 0 then 0 else x
activation (ActLeakyReLU k) x = if x < 0 then shiftR x (fromEnum k) else x

type Value = Signed 16
type Acc = Signed 48

-- | Input memory address: buffer bit ++ input index (10 bit).
type InAddr = Unsigned 11

-- | One input bank: read row, write enable, write row, write data -> data of
-- the row read in the previous cycle (readLatency = 1, like 'blockRam').
type InBank dom
  = Clock dom -> Signal dom (Unsigned 16) -> Signal dom Bool
  -> Signal dom (Unsigned 16) -> Signal dom Value -> Signal dom Value

-- | Default 'InBank': a zero-initialised block RAM of n rows.
inBankRam :: (KnownDomain dom, KnownNat n) => SNat n -> InBank dom
inBankRam n clk rdRow we wrRow wrData =
  E.blockRam clk enableGen (replicate n 0) rdRow (mux we (Just <$> bundle (wrRow, wrData)) (pure Nothing))

-- | Weight ROM of w-bit words. Without 'wrEarly': the read address of cycle t
-- (sWPtr t) comes in in cycle t, its data in t+1 (latency 1). With 'wrEarly'
-- the engine sends in cycle t the read address of cycle t+2 (combinational,
-- = sWPtr of the next state plus its Run increment) and the ROM delivers it
-- in t+3 (latency 3), i.e. in the same cycle as the latency-1 ROM.
data WRom dom w = WRom
  { wrEarly :: Bool
  , wrRead  :: Signal dom (Unsigned 24) -> Signal dom (BitVector w)
  }

-- | One ROM, read latency 1.
romFlat :: (HiddenClockResetEnable dom, KnownNat nW, KnownNat w) => MemBlob nW w -> WRom dom w
romFlat blob = WRom False (romBlob blob)

-- | A plain lo-bit register (no reset, starts at 0): the stage-1 address
-- register of one 'romSplit' column. Each column gets its own instance; on
-- the ASIC the generated core makes it a separate component (nn_rom_areg,
-- hw/asic/rtl/sb_rom_areg.v) so that synthesis cannot merge the copies.
-- The second argument is the column number (constant, unused): without it
-- all calls are the same expression and Clash shares them into one register.
type ARegFn dom lo = Clock dom -> Signal dom (Unsigned 8) -> Signal dom (Unsigned lo) -> Signal dom (Unsigned lo)

aRegDelay :: (KnownDomain dom, KnownNat lo) => ARegFn dom lo
aRegDelay clk _ = E.delay clk enableGen 0

-- | Stage 1 of 'romSplit': all k columns read row a, each column through its
-- own address register (see 'loadBlobWCols'); outputs registered.
type RomCols dom lo k w = ARegFn dom lo -> Signal dom (Unsigned lo) -> Signal dom (Vec k (BitVector w))

-- | Two-stage ROM: column h (one ROM of 2^lo rows) holds the words
-- a = h*2^lo + row for row = 0 .. 2^lo-1 (see 'loadBlobWCols'). Stage 1 reads
-- row (a mod 2^lo) of every column, each column from its own copy of the
-- address register (so no address bit drives all k columns); stage 2 picks
-- column (a div 2^lo). Addresses past the last word read 0.
-- Timing (address sent in cycle t): address registers at t+1, column outputs
-- registered at t+2, picked word at t+3 (latency 3, as 'wrEarly' expects).
romSplit
  :: forall dom k lo w
   . (HiddenClockResetEnable dom, KnownNat k, 1 <= k, KnownNat lo, KnownNat w)
  => SNat lo -> ARegFn dom lo -> RomCols dom lo k w -> WRom dom w
romSplit SNat areg cols = WRom True rd
  where
    rd aNext = register 0 (pick <$> words' <*> register 0 (register 0 hi))
      where
        lo = (resize :: Unsigned 24 -> Unsigned lo) <$> aNext
        words' = cols areg lo
        hi = (`shiftR` natToNum @lo) <$> aNext
    pick :: Vec k (BitVector w) -> Unsigned 24 -> BitVector w
    pick ws h
      | h < natToNum @k = ws !! h
      | otherwise = 0

-- | Output memory address: buffer bit ++ output index (9 bit).
type OutAddr = Unsigned 10

data Phase = Idle | Run | Wait | Flush | Tail
  deriving (Generic, NFDataX, Eq, Show)

-- | Bookkeeping that travels with a MAC operation through the pipeline.
data Tag = Tag
  { tFirst :: Bool
  , tIn    :: Bool -- ^ operand comes from the input buffer (layer 0)
  }
  deriving (Generic, NFDataX, Show)

data RdSel = FromReg | FromIn | FromOut
  deriving (Generic, NFDataX, Eq, Show)

data St nl n wb = St
  { sPhase  :: Phase
  , sDone   :: Bool
  , sFill   :: Bit                        -- ^ input buffer for bus writes
  , sBuf    :: Bit                        -- ^ buffer of the current/last run
  , sLayer  :: Index nl
  , sG      :: Unsigned 16                -- ^ first neuron of the current group
  , sI      :: Unsigned 16                -- ^ input index (Run)
  , sK      :: Unsigned 16                -- ^ step counter (Wait/Flush/Tail)
  , sWPtr   :: Unsigned 24                -- ^ weight word of the next issue; 0 while idle
  , sBPtr   :: Unsigned 16                -- ^ bias of the group's first neuron
  , sP1     :: Maybe Tag                  -- ^ RAM/ROM data valid this cycle
  , sP2     :: Maybe (Tag, Value, Vec n (Signed wb)) -- ^ registered operand and weights
  , sAcc    :: Vec n Acc
  , sF1     :: Maybe (Unsigned 16, Acc)   -- ^ flushed neuron + acc; its bias is valid now
  , sWr     :: Maybe (Bool, Unsigned 16, Value) -- ^ pending result write (final?, addr, value)
  , sCycles :: Unsigned 32                -- ^ running cycle counter
  , sLastCy :: Unsigned 32                -- ^ cycles of the last completed run
  , sCount  :: Unsigned 32
  , sMaxV   :: Value
  , sMaxI   :: Unsigned 16
  , sArg    :: Vec 2 (Unsigned 16)
  , sRdReg  :: BitVector 32
  , sRdSel  :: RdSel
  }
  deriving (Generic, NFDataX)

initSt :: (KnownNat nl, KnownNat n, KnownNat wb) => St nl n wb
initSt =
  St Idle False 0 0 0 0 0 0 0 0 Nothing Nothing (repeat 0) Nothing Nothing 0 0 0 minBound 0
    (repeat 0) 0 FromReg

coreId :: BitVector 32
coreId = 0x4E4E4334

nnCore
  :: forall dom nl nAct nInBank nOutMem n wb nW nB
   . ( HiddenClockResetEnable dom, KnownNat nl, 1 <= nl, KnownNat nAct
     , KnownNat nInBank, KnownNat nOutMem, KnownNat n, 1 <= n, KnownNat wb, 1 <= wb, wb <= 16 )
  => NetInfo
  -> Vec nl LayerDesc
  -> SNat nAct                 -- ^ activation memory words (hidden layers only)
  -> SNat nInBank              -- ^ rows per input bank (2 buffers x ceil(inputs/2))
  -> SNat nOutMem              -- ^ output memory words (2 buffers x outputs)
  -> SNat n                    -- ^ MAC lanes
  -> SNat wb                   -- ^ stored weight width
  -> InBank dom                -- ^ input bank of nInBank rows (e.g. 'inBankRam')
  -> WRom dom (n * wb)         -- ^ weight words, lane 0 in the top wb bits
  -> MemBlob nB 16
  -> Signal dom (BitVector 12) -- ^ avs_address (words)
  -> Signal dom Bit            -- ^ avs_read
  -> Signal dom Bit            -- ^ avs_write
  -> Signal dom (BitVector 32) -- ^ avs_writedata
  -> Signal dom (BitVector 32) -- ^ avs_readdata
nnCore ni layers nAct _ nOutMem SNat SNat inBank wRom bBlob addr _rd wr wdata = readdata
  where
    (inRdAddr, inWrA, inWrB, actRdAddr, actWr, outRdAddr, outWr, wAddr, bAddr, readdata) =
      mealyB (step @nl @n @wb ni layers (wrEarly wRom)) initSt
        (addr, bitToBool <$> wr, wdata, inRd, actRd, outRd, wRd, bRd)

    -- The step function works on logical addresses (buffer bit ++ index); the
    -- memories are sized to the network, buffer 1 follows buffer 0. step only
    -- issues in-range addresses.
    -- Input memory: element a lives in bank (a mod 2), row (a div 2). A and B
    -- never hit the same bank in one cycle (packed lo/hi have different parity).
    inRowsPerBuf = natToNum @nInBank `shiftR` 1 :: Unsigned 16
    inRow :: InAddr -> Unsigned 16
    inRow a = (if testBit a 10 then inRowsPerBuf else 0) + resize (shiftR (a .&. 1023) 1)
    bankWrite :: Bool -> Maybe (InAddr, Value) -> Maybe (InAddr, Value) -> Maybe (Unsigned 16, Value)
    bankWrite odd' a b = case pick a of
      Just w -> Just w
      Nothing -> pick b
      where
        pick (Just (ad, v)) | testBit ad 0 == odd' = Just (inRow ad, v)
        pick _ = Nothing
    bank odd' = inBank hasClock (inRow <$> inRdAddr) (isJust <$> w) (maybe 0 fst <$> w) (maybe 0 snd <$> w)
      where w = bankWrite odd' <$> inWrA <*> inWrB
    bank0 = bank False
    bank1 = bank True
    oddRd = register False ((`testBit` 0) <$> inRdAddr)
    inRd = mux oddRd bank1 bank0

    outPerBuf = natToNum @nOutMem `shiftR` 1 :: Unsigned 16
    outRow :: OutAddr -> Unsigned 16
    outRow a = (if testBit a 9 then outPerBuf else 0) + resize (a .&. 511)

    actRd = blockRam (replicate nAct 0) actRdAddr actWr
    outRd = blockRam (replicate nOutMem 0) (outRow <$> outRdAddr) (fmap (\(a, v) -> (outRow a, v)) <$> outWr)
    wRd = (map unpack . (unpack :: BitVector (n * wb) -> Vec n (BitVector wb))) <$> wrRead wRom wAddr
    bRd = unpack <$> romBlob bBlob bAddr

step
  :: forall nl n wb
   . (KnownNat nl, 1 <= nl, KnownNat n, 1 <= n, KnownNat wb, wb <= 16)
  => NetInfo
  -> Vec nl LayerDesc
  -> Bool                      -- ^ weight ROM wants the address one cycle early
  -> St nl n wb
  -> (BitVector 12, Bool, BitVector 32, Value, Value, Value, Vec n (Signed wb), Value)
  -> ( St nl n wb
     , ( InAddr, Maybe (InAddr, Value), Maybe (InAddr, Value)
       , Unsigned 16, Maybe (Unsigned 16, Value)
       , OutAddr, Maybe (OutAddr, Value)
       , Unsigned 24, Unsigned 16, BitVector 32 ) )
step ni layers early s (addr, wr, wdata, inRd, actRd, outRd, ws, bRd) =
  ( s'
  , ( inRdAddr, inWriteA, inWriteB, actRdAddr, actWrite, outRdAddr, outWrite
    , if early then wEarly else sWPtr s, sBPtr s + sK s, readdata ) )
  where
    -- read address two cycles ahead: sWPtr only counts up during Run (and is
    -- 0 while idle), so sWPtr of cycle t+2 = next sWPtr + its Run increment
    wEarly = sWPtr s' + (if sPhase s' == Run then 1 else 0)
    frac = fromEnum (niFrac ni)
    lanes = natToNum @n :: Unsigned 16
    idle = sPhase s == Idle
    ld = layers !! sLayer s
    isFinal = sLayer s == maxBound

    inAddr :: Bit -> Unsigned 16 -> InAddr
    inAddr b i = unpack (pack b ++# slice d9 d0 (pack i))
    outAddr :: Bit -> Unsigned 16 -> OutAddr
    outAddr b o = unpack (pack b ++# slice d8 d0 (pack o))

    -- ---- Bus decode -------------------------------------------------------
    region = slice d11 d10 addr
    idx = unpack (zeroExtend (slice d9 d0 addr)) :: Unsigned 16
    inInput = region == 1 && idx < niInputs ni
    inOutput = region == 2 && (idx .&. 511) < niOutputs ni
    loAddr = shiftL idx 1
    hiAddr = loAddr + 1
    inPacked = region == 3 && loAddr < niInputs ni
    hiValid = hiAddr < niInputs ni
    loHalf = unpack (slice d15 d0 wdata) :: Value
    hiHalf = unpack (slice d31 d16 wdata) :: Value
    start = wr && region == 0 && idx == 1 && testBit wdata 0 && idle

    -- ---- Memory ports -----------------------------------------------------
    -- Read addresses are forced in range when their data is not used (the
    -- memories are sized to the network).
    inRdAddr
      | idle = inAddr (sFill s) (if inInput then idx else 0)
      | otherwise = inAddr (sBuf s) (sI s)
    -- Bus input writes are allowed at any time: they go to the FILL buffer,
    -- which is never the one a running inference reads.
    inWriteA
      | wr && inInput = Just (inAddr (sFill s) idx, loHalf)
      | wr && inPacked = Just (inAddr (sFill s) loAddr, loHalf)
      | otherwise = Nothing
    inWriteB
      | wr && inPacked && hiValid = Just (inAddr (sFill s) hiAddr, hiHalf)
      | otherwise = Nothing
    actRdAddr = if sLayer s == 0 then 0 else ldSrc ld + sI s
    actWrite = case sWr s of
      Just (False, a, v) -> Just (a, v)
      _ -> Nothing
    outRdAddr = if inOutput then unpack (slice d9 d0 (pack idx)) else 0
    outWrite = case sWr s of
      Just (True, o, v) -> Just (outAddr (sBuf s) o, v)
      _ -> Nothing

    -- ---- Read data (registered, readLatency = 1) ---------------------------
    readdata = case sRdSel s of
      FromIn -> pack (resize inRd :: Signed 32)
      FromOut -> pack (resize outRd :: Signed 32)
      FromReg -> sRdReg s
    rdSel'
      | inOutput = FromOut
      | idle && inInput = FromIn
      | otherwise = FromReg
    status = zeroExtend (pack (sFill s, sBuf s, sDone s, not idle)) :: BitVector 32
    regRead = case (region, idx) of
      (0, 0) -> coreId
      (0, 2) -> status
      (0, 3) -> niHash ni
      (0, 4) -> zeroExtend (pack (niInputs ni))
      (0, 5) -> zeroExtend (pack (niOutputs ni))
      (0, 6) -> (resize (pack lanes) :: BitVector 8) ++# pack (niLayers ni) ++# (16 :: BitVector 8)
                  ++# (resize (pack (niFrac ni)) :: BitVector 8)
      (0, 7) -> pack (sLastCy s)
      (0, 8) -> zeroExtend (pack (sArg s !! (0 :: Int)))
      (0, 9) -> zeroExtend (pack (sArg s !! (1 :: Int)))
      (0, 10) -> pack (sCount s)
      _ -> 0

    -- ---- MAC stage 1 -> 2: register operand and weights ---------------------
    -- (no logic behind the memories' read data except the operand select: the
    -- input banks' SRAMs drive their data after the falling edge on the ASIC)
    p2' = fmap (\t -> (t, if tIn t then inRd else actRd, ws)) (sP1 s)

    -- ---- MAC stage 2: multiply and accumulate (all lanes) --------------------
    -- x * stored fits 32 bits (16 x wb, wb <= 16); the layer's weight shift is
    -- applied to the sum in Flush.
    wMul x w = resize (mul x w) :: Signed 32
    acc' = case sP2 s of
      Nothing -> sAcc s
      Just (t, x, ws2) -> zipWith (\a w -> (if tFirst t then 0 else a) + resize (wMul x w)) (sAcc s) ws2

    -- ---- Write-back stage: bias, shift, saturate, activation ---------------
    wr' = case sF1 s of
      Nothing -> Nothing
      Just (o, a0) ->
        let sh = shiftR (a0 + shiftL (resize bRd) frac) frac
            satd
              | sh > resize (maxBound :: Value) = maxBound
              | sh < resize (minBound :: Value) = minBound
              | otherwise = resize sh
         in Just (isFinal, if isFinal then o else ldDst ld + o, activation (ldAct ld) satd)

    -- ---- Argmax, on the registered output-layer result ---------------------
    (maxV', maxI') = case sWr s of
      Just (True, o, v) | v > sMaxV s -> (v, o)
      _ -> (sMaxV s, sMaxI s)

    -- ---- Sequencer ---------------------------------------------------------
    lastI = sI s == ldIn ld - 1
    nValid = min lanes (ldOut ld - sG s)
    lastK = sK s == nValid - 1

    base' = s { sP1 = Nothing, sP2 = p2', sAcc = acc', sF1 = Nothing, sWr = wr'
              , sMaxV = maxV', sMaxI = maxI', sRdReg = regRead, sRdSel = rdSel'
              , sCycles = if idle then sCycles s else sCycles s + 1 }

    s' = case sPhase s of
      Idle
        | start ->
            base' { sPhase = Run, sDone = False, sBuf = sFill s, sFill = complement (sFill s)
                  , sLayer = 0, sG = 0, sI = 0, sWPtr = 0, sBPtr = 0
                  , sCycles = 0, sMaxV = minBound, sMaxI = 0 }
        | otherwise -> base'
      Run ->
        let common = base' { sP1 = Just (Tag (sI s == 0) (sLayer s == 0)), sWPtr = sWPtr s + 1 }
         in if lastI then common { sPhase = Wait, sI = 0, sK = 0 } else common { sI = sI s + 1 }
      Wait
        | sK s == 1 -> base' { sPhase = Flush, sK = 0 }
        | otherwise -> base' { sK = sK s + 1 }
      Flush ->
        let common = base' { sF1 = Just (sG s + sK s, shiftL (acc' !! (0 :: Int)) (fromEnum (ldWShift ld)))
                           , sAcc = acc' <<+ 0 }
         in if lastK
              then common { sPhase = Tail, sK = 0, sBPtr = sBPtr s + nValid }
              else common { sK = sK s + 1 }
      Tail
        | sK s /= 1 -> base' { sK = sK s + 1 }
        | sG s + lanes < ldOut ld -> base' { sPhase = Run, sG = sG s + lanes, sK = 0 }
        | isFinal ->
            base' { sPhase = Idle, sDone = True, sK = 0, sWPtr = 0, sLastCy = sCycles base', sCount = sCount s + 1
                  , sArg = replace (if sBuf s == 1 then 1 else 0 :: Index 2) maxI' (sArg s) }
        | otherwise -> base' { sPhase = Run, sLayer = sLayer s + 1, sG = 0, sK = 0 }

-- | Build a 16-bit 'MemBlob' from a text file with one integer per line,
-- relative to the directory of the module that uses the splice.
loadBlob :: FilePath -> ExpQ
loadBlob rel = do
  loc <- location
  let path = takeDirectory (loc_filename loc) </> rel
  addDependentFile path
  vals <- runIO (P.map P.read . P.lines <$> P.readFile path) :: Q [P.Integer]
  memBlobTH Nothing (P.map P.fromInteger vals :: [Signed 16])

-- | Build a (lanes*bits)-bit 'MemBlob' from a text file with one ROM word per
-- line: @lanes@ integers of @bits@ bits, lane 0 first (= most significant).
loadBlobW :: P.Int -> P.Int -> FilePath -> ExpQ
loadBlobW lanes bits rel = do
  loc <- location
  let path = takeDirectory (loc_filename loc) </> rel
  addDependentFile path
  rows <- runIO (P.map (P.map P.read . P.words) . P.lines <$> P.readFile path) :: Q [[P.Integer]]
  let m = 2 P.^ bits
      word = P.foldl (\acc v -> acc P.* m P.+ (v `P.mod` m)) 0
  case someNatVal (P.fromIntegral (bits P.* lanes)) of
    SomeNat (_ :: Proxy w) -> memBlobTH Nothing (P.map (P.fromInteger . word) rows :: [BitVector w])

-- | Same file as 'loadBlobW', split into the columns of 'romSplit' with 2^lo
-- rows: column h, row r holds word h*2^lo + r (k = ceil(words / 2^lo)
-- columns, missing words 0). The result is the stage-1 read ('RomCols'),
-- unrolled: Clash needs every blob as a literal argument of 'romBlob', which
-- a 'map' over a Vec of blobs does not give it.
loadBlobWCols :: P.Int -> P.Int -> P.Int -> FilePath -> ExpQ
loadBlobWCols lanes bits lo rel = do
  loc <- location
  let path = takeDirectory (loc_filename loc) </> rel
  addDependentFile path
  rows <- runIO (P.map (P.map P.read . P.words) . P.lines <$> P.readFile path) :: Q [[P.Integer]]
  let m = 2 P.^ bits
      word = P.foldl (\acc v -> acc P.* m P.+ (v `P.mod` m)) 0
      nRows = 2 P.^ lo
      k = (P.length rows P.+ nRows P.- 1) `P.div` nRows
      ws = P.map word rows P.++ P.replicate (k P.* nRows P.- P.length rows) 0
      col h = P.take nRows (P.drop (h P.* nRows) ws)
  case someNatVal (P.fromIntegral (bits P.* lanes)) of
    SomeNat (_ :: Proxy w) ->
      [| \areg a -> bundle
           $( P.foldr
                (\h acc -> [| romBlob $(memBlobTH Nothing (P.map P.fromInteger (col h) :: [BitVector w]))
                                (areg hasClock (pure (P.fromIntegral (h :: P.Int))) a) :> $acc |])
                [| Nil |] [0 .. k P.- 1] ) |]
