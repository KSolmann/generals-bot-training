# Implemented competition-fork changes

Legend:

- Green: new competition-fork subsystem.
- Yellow: substantially changed inherited subsystem.
- Grey: retained inherited foundation.
- Blue: packaging and verification.

```mermaid
flowchart TD
    YAML["Integrated 8.87M league configuration"]:::new
    CFG["config.py<br/>new options, guards and path handling"]:::changed
    MAIN["main.py<br/>league-aware optimizer sizing"]:::changed

    ENGINE["Generals game engine"]:::old
    COMMON["Legacy 38-channel observation adapter"]:::old
    CMASK["Shared authoritative castle legality"]:::changed

    LEAGUE["Frozen-opponent league collector"]:::new
    SELF["Self-play symmetry integration"]:::changed
    SYM["Exact D4 rollout augmentation"]:::new

    PPO["PPO training rework"]:::changed
    ROLES["Independent policy, critic<br/>and castle populations"]:::new
    RAMP["Resume-safe league warmup and ramp"]:::new

    MODEL["Transformer model family"]:::changed
    FACTOR["Factorized source/mode policy"]:::new
    CONV["Efficient local convolution stem"]:::new
    FEATURES["12 competition-aware feature planes"]:::new
    TACTIC["Conservative tactical verifier"]:::new

    MAGNET["Selective castle specialist"]:::changed
    EVAL["Regular + EMA mixed-model evaluation"]:::changed
    AGENT["Architecture-aware checkpoint loading"]:::changed

    PACK["Complete tracked generals/core package"]:::verify
    TESTS["28 fork tests and clean-clone verification"]:::verify

    YAML --> CFG --> MAIN
    MAIN --> ENGINE
    MAIN --> MODEL
    MAIN --> PPO

    ENGINE --> COMMON
    COMMON --> SELF
    ENGINE --> LEAGUE
    CMASK --> SELF
    CMASK --> LEAGUE
    SYM --> SELF
    SYM --> LEAGUE

    SELF --> PPO
    LEAGUE --> PPO
    PPO --> ROLES
    PPO --> RAMP
    MAGNET --> PPO

    MODEL --> FACTOR
    MODEL --> CONV
    MODEL --> FEATURES
    MODEL --> TACTIC

    AGENT --> LEAGUE
    AGENT --> EVAL
    EVAL --> PPO

    PACK -. makes clone complete .-> ENGINE
    TESTS -. verifies .-> PPO
    TESTS -. verifies .-> MODEL
    TESTS -. verifies .-> LEAGUE

    classDef new fill:#d1fae5,stroke:#059669,color:#064e3b,stroke-width:2px;
    classDef changed fill:#fef3c7,stroke:#d97706,color:#78350f,stroke-width:2px;
    classDef old fill:#f3f4f6,stroke:#6b7280,color:#111827;
    classDef verify fill:#dbeafe,stroke:#2563eb,color:#1e3a8a,stroke-width:2px;
```

## Training populations introduced by the competition fork

```mermaid
flowchart TD
    ALL["All 16,384 learner rollout states"]
    CRITIC["Critic population<br/>all valid states"]:::new
    POLICY["Policy population<br/>top 25% by absolute advantage<br/>4,096 states"]:::changed
    CASTLE["Castle-teacher population<br/>every independently approved state"]:::new

    ALL --> CRITIC
    ALL --> POLICY
    ALL --> CASTLE

    CRITIC --> VL["Distributional value loss"]
    POLICY --> PL["Clipped PPO policy loss"]
    POLICY --> ENT["Entropy term"]
    POLICY --> MAG["Competition-magnet KL"]
    CASTLE --> CL["Castle imitation loss"]

    VL --> TOTAL["Total loss"]
    PL --> TOTAL
    ENT --> TOTAL
    MAG --> TOTAL
    CL --> TOTAL

    TOTAL --> OPT["Gradient clipping + Adam"]
    OPT --> LIVE["Updated regular weights"]
    OPT --> EMA["EMA weights"]

    classDef new fill:#d1fae5,stroke:#059669,color:#064e3b,stroke-width:2px;
    classDef changed fill:#fef3c7,stroke:#d97706,color:#78350f,stroke-width:2px;
```
