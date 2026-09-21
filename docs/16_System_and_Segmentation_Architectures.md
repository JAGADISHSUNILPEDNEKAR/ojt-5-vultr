# Document 16 — System and Segmentation Architectures

This document provides the authoritative, complete visual diagrams for the **BraTS 3D Medical Segmentation System**, covering:
1. **The Exact 3D U-Net Neural Network Architecture** (layer dimensions, channels, skip connections).
2. **The 3D Volumetric Inference & Post-Processing Pipeline** (NIfTI ingestion to segmentation artifact).
3. **The End-to-End Scalable Cloud System Architecture** (Vercel, AWS ECS, S3, GPU Worker Pool, Redis, Aurora Postgres).
4. **The Job Lifecycle & Asynchronous State Flow** (upload, queuing, execution, polling, visualization).

---

## 1. The Exact 3D U-Net Segmentation Architecture

The segmentation model is a custom 3D U-Net reconstructed verbatim from the training notebook (`Section 12`) and verified against `best_model.pth`. It contains **18,774,756 trainable parameters**.

* **Input:** 4-channel 3D patch $(4 \times 128 \times 128 \times 128)$ — Channels: `[T1, T1ce, T2, FLAIR]`.
* **Channel Schedule:** `[32, 64, 128, 256, 320]` across 5 encoder stages.
* **Normalization & Activation:** `InstanceNorm3d(affine=True)` and `LeakyReLU(negative_slope=0.01)`.
* **Downsampling:** Strided 3D Convolution (`kernel_size=2, stride=2`).
* **Upsampling:** 3D Transposed Convolution (`kernel_size=2, stride=2`) followed by skip concatenation and `ConvBlock3D`.
* **Output Head:** $1 \times 1 \times 1$ `Conv3d(32, 4)` producing raw logits for 4 classes.

```mermaid
flowchart TB
    subgraph Input ["Input Patch (4 x 128 x 128 x 128)"]
        IN["4 Channels: T1, T1ce, T2, FLAIR"]
    end

    subgraph Encoder ["5-Stage 3D Encoder"]
        E0["Encoder Stage 0<br/>ConvBlock3D (4 -> 32)<br/>Shape: [32, 128, 128, 128]"]
        D0["Down3D (Stride 2)<br/>Shape: [32, 64, 64, 64]"]

        E1["Encoder Stage 1<br/>ConvBlock3D (32 -> 64)<br/>Shape: [64, 64, 64, 64]"]
        D1["Down3D (Stride 2)<br/>Shape: [64, 32, 32, 32]"]

        E2["Encoder Stage 2<br/>ConvBlock3D (64 -> 128)<br/>Shape: [128, 32, 32, 32]"]
        D2["Down3D (Stride 2)<br/>Shape: [128, 16, 16, 16]"]

        E3["Encoder Stage 3<br/>ConvBlock3D (128 -> 256)<br/>Shape: [256, 16, 16, 16]"]
        D3["Down3D (Stride 2)<br/>Shape: [256, 8, 8, 8]"]

        BN["Bottleneck (Stage 4)<br/>ConvBlock3D (256 -> 320)<br/>Shape: [320, 8, 8, 8]"]
    end

    subgraph Decoder ["4-Stage 3D Decoder"]
        UP3["Up3D: ConvTranspose3d (320 -> 320)<br/>Concat Skip 3 (320 + 256 = 576)<br/>ConvBlock3D (576 -> 256)<br/>Shape: [256, 16, 16, 16]"]
        
        UP2["Up3D: ConvTranspose3d (256 -> 256)<br/>Concat Skip 2 (256 + 128 = 384)<br/>ConvBlock3D (384 -> 128)<br/>Shape: [128, 32, 32, 32]"]
        
        UP1["Up3D: ConvTranspose3d (128 -> 128)<br/>Concat Skip 1 (128 + 64 = 192)<br/>ConvBlock3D (192 -> 64)<br/>Shape: [64, 64, 64, 64]"]
        
        UP0["Up3D: ConvTranspose3d (64 -> 64)<br/>Concat Skip 0 (64 + 32 = 96)<br/>ConvBlock3D (96 -> 32)<br/>Shape: [32, 128, 128, 128]"]
    end

    subgraph Output ["Output Head"]
        HEAD["Final Conv3d (1x1x1, 32 -> 4)<br/>Shape: [4, 128, 128, 128]<br/>Logits: BG, NCR, ED, ET"]
    end

    %% Forward Connections
    IN --> E0
    E0 --> D0 --> E1
    E1 --> D1 --> E2
    E2 --> D2 --> E3
    E3 --> D3 --> BN

    BN --> UP3
    UP3 --> UP2
    UP2 --> UP1
    UP1 --> UP0
    UP0 --> HEAD

    %% Skip Connections
    E3 -.->|"Skip 3 (256 ch)"| UP3
    E2 -.->|"Skip 2 (128 ch)"| UP2
    E1 -.->|"Skip 1 (64 ch)"| UP1
    E0 -.->|"Skip 0 (32 ch)"| UP0

    classDef enc fill:#1e293b,stroke:#3b82f6,stroke-width:2px,color:#f8fafc;
    classDef dec fill:#1e293b,stroke:#10b981,stroke-width:2px,color:#f8fafc;
    classDef head fill:#1e293b,stroke:#f59e0b,stroke-width:2px,color:#f8fafc;
    class E0,E1,E2,E3,D0,D1,D2,D3,BN enc;
    class UP3,UP2,UP1,UP0 dec;
    class HEAD,IN head;
```

### Internal ConvBlock3D Structure
Every `ConvBlock3D(in_ch, out_ch)` performs two successive convolutions with zero bias:
```mermaid
flowchart LR
    X["Input Tensor"] --> C1["Conv3d (3x3x3, bias=False)"]
    C1 --> IN1["InstanceNorm3d (affine=True)"]
    IN1 --> LR1["LeakyReLU (slope=0.01)"]
    LR1 --> C2["Conv3d (3x3x3, bias=False)"]
    C2 --> IN2["InstanceNorm3d (affine=True)"]
    IN2 --> LR2["LeakyReLU (slope=0.01)"]
    LR2 --> OUT["Output Tensor"]

    classDef block fill:#0f172a,stroke:#64748b,stroke-width:1px,color:#f1f5f9;
    class X,C1,IN1,LR1,C2,IN2,LR2,OUT block;
```

---

## 2. End-to-End 3D Volumetric Segmentation Pipeline

This pipeline transforms raw NIfTI patient volumes into validated 3D segmentations, volumetric measurements, and WebGL surface meshes:

```mermaid
flowchart TD
    subgraph Step1 ["1. Multi-Modal Ingestion & Validation"]
        A["4 NIfTI Volumes:<br/>T1, T1ce, T2, FLAIR<br/>(240 x 240 x 155)"] --> B["NIfTI Header & Geometry Validation<br/>(Verify shape parity, affine match, orientation)"]
    end

    subgraph Step2 ["2. Preprocessing (Notebook Section 8.3)"]
        B --> C["Foreground Bounding Box<br/>Union non-zero voxels across all 4 modalities<br/>+ 4-voxel margin"]
        C --> D["Foreground-Only Z-Score Normalization<br/>mean/std computed strictly over voxels != 0<br/>Background locked at 0.0"]
        D --> E["Crop to Foreground BBox<br/>Stack into (4, D_crop, H_crop, W_crop)"]
    end

    subgraph Step3 ["3. Gaussian Sliding-Window Inference (Sections 16.1 & 19.1)"]
        E --> F["End-Only Zero Padding<br/>Pad spatial dimensions to >= 128^3"]
        F --> G["Tiling Grid (0.5 Overlap, Stride = 64)<br/>Extract (1, 4, 128, 128, 128) Patches"]
        G --> H["Model Forward Pass (PyTorch)<br/>Logits -> Softmax Probabilities"]
        H --> I["Gaussian Kernel Weighted Blending<br/>prob_map += probs * gaussian_weight<br/>weight_map += gaussian_weight"]
        I --> J["Normalization<br/>prob_map /= clip(weight_map, 1e-8)<br/>Crop back to unpadded shape"]
    end

    subgraph Step4 ["4. Post-Processing (Sections 19.2, 20.1 & 21.1)"]
        J --> K["Argmax over 4 classes<br/>Output internal labels {0, 1, 2, 3}"]
        K --> L["Connected Component Filter (scipy.ndimage)<br/>Remove spurious clusters < 50 voxels"]
        L --> M["Label Remapping to BraTS Format<br/>Internal {0, 1, 2, 3} -> BraTS {0, 1, 2, 4}<br/>(0=BG, 1=NCR/NET, 2=ED, 4=ET)"]
        M --> N["Un-Crop / Inverse Geometry Restoration<br/>Embed into original (240 x 240 x 155) array<br/>Preserve input affine, qform/sform codes"]
    end

    subgraph Step5 ["5. Artifacts & Client Delivery"]
        N --> O1["segmentation.nii.gz<br/>(NIfTI artifact)"]
        N --> O2["Marching Cubes Algorithm<br/>(Surface Mesh Extraction -> Decimated GLB/JSON)"]
        N --> O3["Quantitative Measurements<br/>(Volume in mm^3, Dice / HD95 if GT provided)"]
    end

    classDef p1 fill:#1e293b,stroke:#3b82f6,stroke-width:2px,color:#f8fafc;
    classDef p2 fill:#1e293b,stroke:#8b5cf6,stroke-width:2px,color:#f8fafc;
    classDef p3 fill:#1e293b,stroke:#06b6d4,stroke-width:2px,color:#f8fafc;
    classDef p4 fill:#1e293b,stroke:#10b981,stroke-width:2px,color:#f8fafc;
    classDef p5 fill:#1e293b,stroke:#f59e0b,stroke-width:2px,color:#f8fafc;
    class A,B p1;
    class C,D,E p2;
    class F,G,H,I,J p3;
    class K,L,M,N p4;
    class O1,O2,O3 p5;
```

---

## 3. End-to-End Production Cloud Scalable Architecture

This architecture cleanly separates **interactive client rendering**, **stateless API routing**, and **heavy GPU deep learning execution**:

```mermaid
flowchart TB
    subgraph Client ["Client Tier (Browser)"]
        Browser["React 18 SPA (Vite + Tailwind CSS)<br/>• 2D Orthogonal Slice Viewer (Canvas)<br/>• 3D Interactive Mesh Viewer (react-three-fiber)"]
    end

    subgraph Edge ["Edge & CDN Tier"]
        Vercel["Vercel Global Edge Network<br/>(Static Assets & SPA Hosting)"]
        S3Direct["Pre-Signed Direct Uploads<br/>(Browser -> S3 Multipart Upload)"]
    end

    subgraph Gateway ["API Gateway Tier (Stateless)"]
        ALB["Application Load Balancer (ALB)"]
        FastAPI["FastAPI Cluster (AWS ECS Fargate)<br/>• NIfTI validation & case creation<br/>• Job submission (returns 202 Accepted)<br/>• Status polling & metadata endpoints"]
    end

    subgraph StorageTier ["Data & Message Tier"]
        Postgres[(AWS Aurora / RDS PostgreSQL)<br/>Cases, Jobs, Results, Metrics]
        Broker[(Message Broker: Redis / AWS SQS)<br/>Persistent FIFO Task Queue]
        S3[(AWS S3 Object Storage)<br/>Raw Scans, segmentation.nii.gz, GLB Meshes]
    end

    subgraph ComputeTier ["ML Inference Tier (Autoscaling)"]
        WorkerPool["GPU Worker Pool (EC2 g5.xlarge / Modal / RunPod)<br/>• 1x NVIDIA A10G (24 GB VRAM)<br/>• PyTorch 3D U-Net Inference<br/>• Connected Component Filtering<br/>• Marching Cubes Mesh Generation"]
    end

    Browser -->|Load Web App| Vercel
    Browser -->|1. Direct Upload 150MB Scans| S3Direct --> S3
    Browser -->|2. REST /api/v1/cases| ALB --> FastAPI
    
    FastAPI -->|Write Metadata| Postgres
    FastAPI -->|Enqueue Job ID| Broker
    
    Broker -->|Pull Job Task| WorkerPool
    WorkerPool -->|Read 4 Modalities| S3
    WorkerPool -->|Run 3D Sliding Window| WorkerPool
    WorkerPool -->|Write segmentation.nii.gz + Meshes| S3
    WorkerPool -->|Update Job Status to COMPLETED| Postgres
    
    Browser -->|3. Poll /api/v1/jobs/{id}| FastAPI
    FastAPI -->|Query Status| Postgres
    Browser -->|4. Stream Artifacts for Rendering| S3

    classDef c1 fill:#0f172a,stroke:#38bdf8,stroke-width:2px,color:#f8fafc;
    classDef c2 fill:#0f172a,stroke:#a855f7,stroke-width:2px,color:#f8fafc;
    classDef c3 fill:#0f172a,stroke:#22c55e,stroke-width:2px,color:#f8fafc;
    classDef c4 fill:#0f172a,stroke:#eab308,stroke-width:2px,color:#f8fafc;
    class Browser,Vercel,S3Direct c1;
    class ALB,FastAPI,Postgres,Broker,S3 c2;
    class WorkerPool c3;
```

---

## 4. Asynchronous Job Lifecycle & State Machine

Because 3D volumetric inference is asynchronous, requests follow a non-blocking `202 Accepted` pattern:

```mermaid
stateDiagram-v2
    [*] --> UPLOADING: User uploads 4 modalities (T1, T1ce, T2, FLAIR)
    UPLOADING --> READY: All modalities validated against spatial schema
    READY --> QUEUED: POST /cases/{id}/predict (returns 202 Accepted + JobID)
    
    state QUEUED {
        [*] --> InBrokerQueue: Message pushed to Redis / SQS
    }

    QUEUED --> RUNNING: GPU worker acquires job
    
    state RUNNING {
        [*] --> Preprocessing: Union BBox + Foreground Z-Score
        Preprocessing --> SlidingWindow: 128^3 Gaussian Tiling
        SlidingWindow --> PostProcessing: CC Filter (min 50 voxels) + Label Remap
        PostProcessing --> MeshExtraction: Marching Cubes (Decimated GLB)
        MeshExtraction --> MetricsComputation: Volumes (mm^3) + Dice/HD95 (if GT)
    }

    RUNNING --> COMPLETED: Artifacts written to S3 & DB updated
    RUNNING --> FAILED: Validation error, unreadable NIfTI, or OOM crash

    COMPLETED --> [*]: Frontend retrieves result & visualizes 2D/3D
    FAILED --> [*]: Frontend displays actionable diagnostic banner
```

---

## 5. Architectural Parity Matrix (Notebook vs Production)

| Feature | Research Notebook (`Section`) | Production Codebase | Parity Check |
| :--- | :--- | :--- | :--- |
| **Model** | Custom 3D U-Net (§12) | `app/inference/brats/model.py` | 18,774,756 params (Exact match) |
| **Channels** | `[32, 64, 128, 256, 320]` (§12.3) | `BratsModelConfig.base_channels=32` | Exact match |
| **Input Order** | `[T1, T1ce, T2, FLAIR]` (§8.3) | `MODALITY_ORDER` constant | Exact match |
| **Normalization** | Foreground Z-score (§8.3) | `foreground_zscore_normalize` | Exact match |
| **Patch Size** | $128 \times 128 \times 128$ (§9.1) | `BratsPatchConfig.selected_size` | Exact match |
| **Sliding Window** | 0.5 overlap, stride 64 (§16.1) | `sliding_window_infer` | Exact match |
| **Blending** | Separable Gaussian, $\sigma=16$ (§19.1) | `make_gaussian_weight_kernel` | Exact match |
| **Post-Processing**| Connected Components $\ge 50$ (§20.1) | `connected_component_filter` | Exact match |
| **Labels** | Internal $\{0,1,2,3\} \rightarrow \{0,1,2,4\}$ (§19.2) | `internal_to_brats_labels` | Exact match |
