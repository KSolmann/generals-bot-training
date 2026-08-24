# Repository architecture

```mermaid
flowchart TD
    CMD["Command line<br/>python main.py --config ..."]
    YAML["configs/competition_v2_9m_league_50k.yaml"]
    CFG["config.py<br/>YAML parsing, validation,<br/>relative checkpoint paths"]
    MAIN["main.py<br/>startup and orchestration"]

    CMD --> MAIN
    YAML --> CFG --> MAIN

    subgraph Engine["Generals game engine — generals/"]
        ENV["core/env.py<br/>GeneralsEnv: reset, step, map pools"]
        GAME["core/game.py<br/>state, combat, victory"]
        GRID["core/grid.py<br/>map generation"]
        OBS["core/observation.py<br/>fog-limited observations"]
        ACTION["core/action.py<br/>actions and legal moves"]
        CASTLERULES["modifiers/build_castles.py<br/>castle cost and construction"]
        DEATH["modifiers/deathtouch.py<br/>turn-800 rules"]

        ENV --> GRID
        ENV --> GAME
        ENV --> OBS
        ENV --> CASTLERULES
        ENV --> DEATH
        GAME --> ACTION
    end

    subgraph Networks["Network system — networks/"]
        REG["__init__.py<br/>architecture registry"]
        COMMON["common.py<br/>observation memory and adapters<br/>action encoding and masks"]
        CMASK["castle_mask.py<br/>exact build legality"]
        SYM["symmetry.py<br/>D4 transformations"]
        TRANS["transformer.py<br/>model family"]

        REG --> COMMON
        REG --> TRANS
        COMMON --> CMASK
    end

    MAIN --> ENV
    MAIN --> REG

    subgraph Training["Training system — train/"]
        PPO["ppo.py<br/>master training loop"]
        SELF["rollout_selfplay.py<br/>two-sided self-play collector"]
        LEAGUE["rollout_league.py<br/>learner vs selected opponent"]
        MAGNET["magnet.py<br/>competition and castle teachers"]
        REWARD["rewards.py<br/>win/loss/draw reward"]
        PERIODIC["evaluations.py<br/>periodic evaluation"]

        PPO --> SELF
        PPO --> LEAGUE
        PPO --> MAGNET
        PPO --> REWARD
        PPO --> PERIODIC
    end

    MAIN --> PPO
    ENV --> SELF
    ENV --> LEAGUE
    COMMON --> SELF
    COMMON --> LEAGUE
    CMASK --> SELF
    CMASK --> LEAGUE
    SYM --> SELF
    SYM --> LEAGUE
    TRANS --> SELF
    TRANS --> LEAGUE

    subgraph Evaluation["Checkpoint and opponent system — evals/"]
        AGENT["agent.py<br/>rebuild architecture and load .eqx"]
        REF["ref_eval.py<br/>reference-model evaluation"]
        MATCH["matchup.py<br/>head-to-head and Elo"]
        TOOLS["eval.py / eval_selfplay.py / eval_human.py"]
    end

    PPO --> AGENT
    AGENT --> LEAGUE
    PERIODIC --> AGENT
    PERIODIC --> REF
    REF --> MATCH
    AGENT --> TOOLS

    subgraph Output["Outputs"]
        LOGGER["logger.py<br/>terminal, JSONL, optional W&B"]
        CKPT["checkpoints/run_name/<br/>config, regular, EMA and final .eqx"]
    end

    PPO --> LOGGER
    PPO --> CKPT

    subgraph Verification["Verification"]
        TESTS["tests/<br/>28 unit and integration tests"]
    end

    TESTS -. verifies .-> CFG
    TESTS -. verifies .-> Networks
    TESTS -. verifies .-> Training
```

## Main execution path

```mermaid
sequenceDiagram
    participant User
    participant Main as main.py
    participant Config as config.py
    participant Network as networks/
    participant Env as GeneralsEnv
    participant PPO as train/ppo.py
    participant Rollout as rollout_league.py
    participant Opponent
    participant Eval as evaluations.py
    participant Output as logger/checkpoints

    User->>Main: python main.py --config ...
    Main->>Config: load and validate YAML
    Config-->>Main: effective Config
    Main->>Network: build selected architecture
    Main->>Env: create competition environment and map pool
    Main->>PPO: train(...)
    PPO->>PPO: load frozen 3M/8M agents and initialize EMA

    loop Every iteration
        PPO->>Eval: run scheduled evaluations
        PPO->>PPO: select current-self or frozen opponent
        PPO->>Rollout: collect 128 × 128 learner samples
        Rollout->>Network: learner inference
        Rollout->>Opponent: opponent inference
        Rollout->>Env: step both actions
        Env-->>Rollout: next state, reward, termination
        Rollout-->>PPO: learner rollout batch
        PPO->>PPO: GAE, role-specific losses, Adam update, EMA update
        PPO->>Output: metrics and periodic checkpoints
    end
```
