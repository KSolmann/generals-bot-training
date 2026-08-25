# 8.87M competition model architecture

Selected network: `feature_conv_factorized_history_transformer`.

```mermaid
flowchart TB
    subgraph Observation["1. Observation and memory"]
        GAME["Fog-limited game observation<br/>14 × H × W"]
        PAD["Pad to 21 × 21"]
        BASE["24 base and memory planes"]
        SPHIST["14 spatial history planes<br/>7 friendly + 7 enemy deltas"]
        AUG["Legacy-compatible observation<br/>38 × 21 × 21"]
        TEMP["Separate opponent histories<br/>army 512 + land 512"]

        GAME --> PAD --> BASE
        PAD --> SPHIST
        BASE --> AUG
        SPHIST --> AUG
        PAD --> TEMP
    end

    subgraph TrainingTransform["2. Training-only transform"]
        D4["Random D4 rotation/reflection<br/>observation and mask together"]
        AUG --> D4
    end

    subgraph FeatureStem["3. Engineered features and local stem"]
        F12["12 derived competition planes"]
        F50["Concatenate<br/>50 × 21 × 21"]
        P1["1×1 projection<br/>50 → 128"]
        DW["Depthwise 3×3 convolution<br/>128 channels"]
        GN["GroupNorm + SiLU"]
        MIX["1×1 channel mixer"]
        RES["Residual add + SiLU<br/>128 × 21 × 21"]

        D4 --> F12
        D4 --> F50
        F12 --> F50
        F50 --> P1
        P1 --> DW --> GN --> MIX --> RES
        P1 --> RES
    end

    subgraph SpatialTokens["4. Spatial tokenization"]
        PATCH["3×3 patches on a 7×7 grid"]
        FLAT["49 vectors × 1,152 values"]
        EMBED["Linear 1,152 → 352"]
        PTOK["49 spatial tokens × 352"]

        RES --> PATCH --> FLAT --> EMBED --> PTOK
    end

    subgraph TemporalTokens["5. Temporal encoding"]
        ARMY["Enemy army history<br/>512 → 512 → 352"]
        LAND["Enemy land history<br/>512 → 512 → 352"]
        TTOK["2 temporal tokens × 352<br/>with learned type embeddings"]

        TEMP --> ARMY --> TTOK
        TEMP --> LAND --> TTOK
    end

    subgraph TokenSequence["6. Transformer sequence"]
        VALUE["Learned value token<br/>1 × 352"]
        JOIN["52 tokens × 352<br/>1 value + 2 temporal + 49 spatial"]
        POS["Learned positional encoding"]

        VALUE --> JOIN
        TTOK --> JOIN
        PTOK --> JOIN
        POS --> JOIN
    end

    subgraph Backbone["7. Six pre-normalized transformer blocks"]
        LN1["LayerNorm"]
        ATTN["8-head self-attention<br/>44 dimensions per head"]
        ADD1["Residual add"]
        LN2["LayerNorm"]
        FF["Feed-forward<br/>352 → 1,056 → 352<br/>SiLU"]
        ADD2["Residual add"]
        SIX["Repeat ×6, then final LayerNorm"]

        JOIN --> LN1 --> ATTN --> ADD1
        JOIN --> ADD1
        ADD1 --> LN2 --> FF --> ADD2
        ADD1 --> ADD2
        ADD2 --> SIX
    end

    subgraph Policy["8. Factorized policy head"]
        PATCHOUT["49 final patch embeddings"]
        SOURCE["Source projection<br/>per patch: 352 → 9<br/>unpatch to 441 squares"]
        MODES["Mode projection<br/>per patch: 352 → 81<br/>unpatch to 9 × 441"]
        PASS["Global pass projection<br/>value token: 352 → 1"]
        SMASK["Legal source and mode masks"]
        SSOFT["P(source or pass)"]
        MSOFT["P(mode | source)"]
        JOINT["P(action) = P(source) × P(mode | source)"]
        FLATPOL["Legacy flat policy<br/>10 × 21 × 21 = 4,410 logits"]

        SIX --> PATCHOUT
        PATCHOUT --> SOURCE --> SSOFT
        PATCHOUT --> MODES --> MSOFT
        SIX --> PASS --> SSOFT
        SMASK --> SSOFT
        SMASK --> MSOFT
        SSOFT --> JOINT
        MSOFT --> JOINT
        JOINT --> FLATPOL
    end

    subgraph Critic["9. Distributional value head"]
        VOUT["Final value-token embedding<br/>352"]
        VLOGITS["Linear 352 → 128 bin logits"]
        VD["Return distribution over −1 to +1"]
        VE["Scalar expectation for GAE"]

        SIX --> VOUT --> VLOGITS --> VD --> VE
    end

    subgraph Actions["10. Action selection"]
        SAMPLE["Training: stochastic sample"]
        GREEDY["Evaluation: greedy argmax"]
        VERIFY["Tactical verifier<br/>only guaranteed general captures"]
        DECODE["Decode to<br/>kind, row, column, direction, half"]
        INVERSE["Training: inverse D4 transform"]
        ENGINE["Environment action"]

        FLATPOL --> SAMPLE --> DECODE
        FLATPOL --> GREEDY --> VERIFY --> DECODE
        DECODE --> INVERSE --> ENGINE
    end
```

## Shape summary

| Stage | Shape |
|---|---:|
| Padded board | `21 × 21` |
| Legacy augmented observation | `38 × 21 × 21` |
| Engineered feature planes | `12 × 21 × 21` |
| Convolution input | `50 × 21 × 21` |
| Convolution output | `128 × 21 × 21` |
| Spatial patch grid | `7 × 7` |
| Spatial tokens | `49 × 352` |
| Complete token sequence | `52 × 352` |
| Transformer blocks | `6` |
| Attention heads | `8 × 44` |
| Feed-forward width | `1,056` |
| Flat policy representation | `4,410` |
| Value distribution | `128` bins |
| Parameters | `8,873,979` |

## Components around, but not inside, the model

```mermaid
flowchart LR
    LEAGUE["League opponent selection"]
    SYM["Symmetry augmentation"]
    MODEL["8.87M learned model"]
    PPO["PPO + full-distribution critic"]
    MAG["Competition magnet"]
    CASTLE["Castle specialist"]
    EMA["EMA weight copy"]
    TACTIC["Greedy tactical verification"]

    LEAGUE --> SYM --> MODEL --> PPO --> MODEL
    MAG --> PPO
    CASTLE --> PPO
    MODEL --> EMA
    MODEL --> TACTIC
```

The magnet, castle specialist, symmetry system, opponent pool and tactical
verifier add no learned parameters to the 8.87M network.
