# Pavement surface distress detection based on deep learning: A systematic review
Papers related to pavement surface distress detection from 01/01/2020 to 12/31/2025, including:
- Open-source datasets
- Label tools
- Classical base models codes
- Model architectures
  - YOLO
  - U-Net
  - Transformer
  - Classical or novel CNN architectures
  - GAN
  - Diffusion models
  - 3D models
  - PINN
  - Mamba
  - GCN
- Learning paradigms
  - Transfer learning
  - Semi-supervised
  - Weakly-supervised 
  - Unsupervised/Self-supervised 
  - Reinforce learning 
  - Ensemble learning 
- Inference acceleration


## Interactive review website

This repository also includes an interactive website for exploring the review,
its evidence base, and the accompanying figures. The application source lives
in `app/`, the structured review data is in `app/resources.json`, and the
visual assets are in `public/figures/`.

Node.js `>=22.13.0` is required. To run the website locally:

```bash
npm install
npm run dev
```

Then open `http://localhost:3000`. Use `npm run build` for a production build
and `npm test` to run the rendered-page checks.


## Open-source datasets
- RDD
[Github](https://github.com/sekilab/RoadDamageDetector) [Link](https://data.mendeley.com/datasets/27c8pwsd6v/4)
- CQU-BPDD 
[Github](https://github.com/DearCaat/Pavement-Distress-Classification)
- GAPs
[Project](https://www.tu-ilmenau.de/en/university/departments/department-of-computer-science-and-automation/profile/institutes-and-groups/institute-of-computer-and-systems-engineering/group-for-neuroinformatics-and-cognitive-robotics/data-sets-code/german-asphalt-pavement-distress-dataset-gaps)
- Crack500
[Github](https://github.com/fyangneil/pavement-crack-detection)
- DeepCrack
[Github](https://github.com/qinnzou/DeepCrack)
- Crack Forest 
[Github](https://github.com/cuilimeng/CrackForest-dataset)
- Mendeley Concrete crack dataset 
[Project](https://data.mendeley.com/datasets/5y9wdsg2zt/2)


## Label tools
- LabelImg
[Github](https://github.com/HumanSignal/labelImg)
- LabelMe
[Github](https://labelme.io/)
- Computer Vision Annotation Tool
[Project](https://www.cvat.ai/)


## Classical base models
- YOLO
[Github](https://github.com/ultralytics/ultralytics)
- U-Net
[Paper](https://arxiv.org/pdf/1505.04597)
[Project](https://lmb.informatik.uni-freiburg.de/people/ronneber/u-net/)
- Transformer
[Transformer](https://arxiv.org/pdf/1706.03762)
[Vision Transformer](https://arxiv.org/pdf/2010.11929)
[Detection Transformer](https://github.com/facebookresearch/detr)
[SegFormer](https://github.com/NVlabs/SegFormer)
[CLIP](https://arxiv.org/pdf/2103.00020)
- Segment Anything Models
[Github](https://github.com/facebookresearch/segment-anything)
- Generative Adversarial Nets
[GAN](https://arxiv.org/pdf/1406.2661)
[CGAN](https://arxiv.org/pdf/1411.1784)
[DCGAN](https://arxiv.org/pdf/1511.06434)
[SRGAN](https://arxiv.org/pdf/1609.04802)
[LSGAN](https://arxiv.org/pdf/1611.04076)
[Pix2Pix](https://arxiv.org/pdf/1611.07004)
[WGAN](https://arxiv.org/abs/1701.07875)
[CycleGAN](https://arxiv.org/pdf/1703.10593)
[BEGAN](https://arxiv.org/pdf/1703.10717)
[WGAN-GP](https://arxiv.org/pdf/1704.00028)
[ProGAN](https://arxiv.org/pdf/1710.10196)
[SAGAN](https://arxiv.org/pdf/1805.08318)
[BigGAN](https://arxiv.org/pdf/1809.11096)
[StyleGAN](https://arxiv.org/pdf/1812.04948)
- Diffusion Models
[DDPM](https://arxiv.org/pdf/2006.11239)
[DDIM](https://arxiv.org/pdf/2010.02502)
[DiT](https://arxiv.org/pdf/2212.09748)
[Stable Diffusion](https://arxiv.org/pdf/2112.10752)


## Model architectures
> Classified according to the model and arranged in chronological order.


### YOLO
> 2025
- Comparison of different deep learning algorithms in pavement crack detection
[Paper](https://www.tandfonline.com/doi/full/10.1080/14680629.2025.2498107)
- DMC-YOLOv11: an improved pavement damage detection model based on YOLOv11
[Paper](https://www.tandfonline.com/doi/full/10.1080/21642583.2025.2579987)
- PD-YOLO: A Multi-Scale Pavement Damage Detection Algorithm Based on Wavelet Transform and Global Attention
[Paper](https://ieeexplore.ieee.org/abstract/document/11161129)
- Research on pavement crack detection technology based on improved YOLO11
[Ppaer](https://ieeexplore.ieee.org/abstract/document/11149759)
- PotholeNet11:A YOLO11-Powered Real-Time Framework for Comprehensive Pothole Detection and Road Safety
[Paper](https://ieeexplore.ieee.org/abstract/document/11160097)
- Crack Detection Based on an Enhanced YOLO Method
[Paper](https://ieeexplore.ieee.org/abstract/document/11160593)
- An Enhanced YOLOv11-Based Approach for Pavement Distress Detection via Multi-Scal Feature Fusion and Adaptive Learning
[Paper](https://ieeexplore.ieee.org/abstract/document/11137827?casa_token=VnYyw0BXbuwAAAAA:tdm8L-VIrPxqbexriw3uFwN_8zAoiJYg9Bhd1nmG7wj0DBm7xrccaWDsBPvOArR_UarUtQMOurk)
- Imaging-Based Instance Segmentation of Pavement Cracks Using an Improved YOLOv8 Network
[Paper](https://onlinelibrary.wiley.com/doi/full/10.1155/stc/1660649)
- YOLO-RAPD: Enhanced YOLOv8s-Based Automated Detection of Road Assets and Pavement Distress
[Paper](https://ascelibrary.org/doi/abs/10.1061/JCCEE5.CPENG-6419?casa_token=9bdtShRsRZsAAAAA:Vk38O7l7YpNQq3EiIBGpSacSqk63cbDmVLJUyLtVkYPCNIqNQqLRsFQTbbQBCNfmS0OiMmPSX9z5)
- Design and Implementation of Regional Identification Algorithm for Highway Pavement Diseases Based on UAV Vision and CNN
[Paper](https://ieeexplore.ieee.org/abstract/document/11173545?casa_token=yFdMj9ZU7eUAAAAA:DqWc4GBDFJYaJKtnMKA0TcD89cwvDNfHoTxCeVTtJcdLNMSENSnPEr8OANlPsxuPLSFqB_I9gM4)
- Segmentation and Feature Extraction of Intersecting Cracks in Asphalt Pavement Via Deep Learning and Image Processing
[Paper](https://onlinelibrary.wiley.com/doi/full/10.1155/stc/8687953)
- A Simplified Gaussian Approach for Asphalt Crack Detection based on Deep Learning and RGBimages
[Paper](https://isprs-archives.copernicus.org/articles/XLVIII-G-2025/345/2025/)
- Automated instance segmentation of asphalt pavement patches based on deep learning
[Paper](https://journals.sagepub.com/doi/full/10.1177/14759217241242428?casa_token=4ztJGjhvzoQAAAAA%3AFdXcG492pmXDTvBhmsWPfPbiFwxm1bdU-Z9KRd7jFfp6RYF3X2iemGIRPewU3F9jB7145BEPrG-KcTs)
[Github](https://github.com/716HAZ/PISNet)
- PavD-YOLOv9: An Enhanced Deep Learning Method for Accurate Pavement Distress Detection and Classification
[Paper](https://ieeexplore.ieee.org/abstract/document/11013161?casa_token=orikdWQJIHkAAAAA:b5h1JC5z2jhEEXevtYGyaSttAKj_C4fCDChSJHEM4z5rVpXIC6RggUo6ATdVAbObpSaadUvxil8)
- TC-YOLOv8m: A Road Crack Detection Algorithm Based on YOLOv8m
[Paper](https://ieeexplore.ieee.org/abstract/document/11088815?casa_token=yO5id5RH3nUAAAAA:7eqfx891gr7YRAoDQsYlbfqLHLTC3U50plEXAHTmlGoBvJoGtOoidlNnLtE30qpUlnv3b-iNHzw)
- Crack-DETR: Complex Pavement Crack Detection by Multifrequency Feature Extraction and Fusion
[Paper](https://ieeexplore.ieee.org/abstract/document/10925545?casa_token=lZ0ZeA5VJjYAAAAA:_nYg4eLMlliZfvwX0B4RTVCNnpOEtKqsWPj31wMJ7cqEdPHIszkE0nTVh2zJFj2dc0WtO7VOiIE)
- An Enhanced Pavement Crack Detection Approach Using Improved YOLOv8 Model
[Paper](https://ieeexplore.ieee.org/abstract/document/11065622?casa_token=0OBhL2sjvgAAAAAA:jvgVKWb6ZjCTMYE2UrcY_laoaUcGwsf-wwMf8LX-y_T6MNjpglNLIgWF-lXhxnmYRL81GlIinKU)
- BF-YOLOv8 Based Pavement Defect Detection
[Paper](https://ieeexplore.ieee.org/abstract/document/11010375?casa_token=1IS956pm4TcAAAAA:HdwxQjZFLd0BOPKaGgzr9qVUIfkm9LOElmyNGEt9aJaJU8p_igFMhtJRPQszTPro2R9xwXOTkUM)
- Intelligent recognition and assessment of pavement surface defects based on convolutional neural networks
[Paper](https://iopscience.iop.org/article/10.1088/2631-8695/adde2e/meta)
- Intelligent Road Crack Detection and Analysis Based on Improved YOLOv8
[Paper](https://ieeexplore.ieee.org/abstract/document/11020157?casa_token=9hvMRRVOVkgAAAAA:CdjGuo-f0Tib7kzXRw6FWEbvS2Asr2MbFJRTSD2jRKQnA-50NhGyW6G43Cww7c6My_1Cuw4sRHI)
- Concrete Surface Defect Image Analysis Based on Novel Deep Learning Algorithm
[Paper](https://ieeexplore.ieee.org/abstract/document/10894558?casa_token=WsKveeU1YaUAAAAA:qBmjhf4_efTV-IK543A5wo8_9G4wtVOTddR7CcWPrYhpz3W1PkBOuqZ2EMURL-w6eUi9azUkh5M)
- HPPH: Computer-Vision-Based Service for High-Performance Pavement Health Recognition
[Paper](https://ieeexplore.ieee.org/abstract/document/10869371?casa_token=O5dYZdzReNwAAAAA:YfQ3hYRsgMD65aasTfSesOAeL7vqUKhGjInFJ0dyM9WCNwX8dPTRXngWszG_eFy2hL9eRQgEYrc)
- Research on detection of Pavement Surface Cracks Based on Improved YOLO v11
[Paper](https://ieeexplore.ieee.org/abstract/document/11010552?casa_token=SlAmI0nuAoAAAAAA:vP7Up_cysDJlH98zskj2-nNzYnjoreBnOfgKEBjX_C0h5kfSN5GXPetb58SLoPh4P19iPDBbOSk)
- Automated Overtake Assist System Using YOLOv4 and Mask R-CNN for Enhanced Autonomous Driving
[Paper](https://ieeexplore.ieee.org/abstract/document/11097311)
- Road Lane Detection and Obstacle Recognition using YOLO and OpenCV
[Paper](https://ieeexplore.ieee.org/abstract/document/11042199)
- Vision-Based Robust Lane Detection and Tracking System
[Paper](https://ieeexplore.ieee.org/abstract/document/10989418?casa_token=J9K2sHLUcd8AAAAA:ckzki5sD5dINg7-pVmtR_aWttg0rl7FK9PLdl42av1e2zg7uzD0128aRihzJynblugmbDtu-eRY)
- RADNet: Adaptive Spatial-Dilation Learning for Efficient Road Crack Detection
[Paper](https://ieeexplore.ieee.org/abstract/document/10942320)
- Computer Vision-Based Speed Hump and Pothole Detection System for Vehicles
[Paper](https://ieeexplore.ieee.org/abstract/document/11009443?casa_token=0zwP0qdttUoAAAAA:VQHgxg3agh7FbdnFPiljiR7p_X54mxoHlorSINnrlS8H2WyjEiNbwRJYx0AjaXpSjXr8Ft-y4TQ)
- Research on the Improved YOLOv8-Based Road Damage Detection Model
[Paper](https://ieeexplore.ieee.org/abstract/document/11065007?casa_token=eztvUlDHmLwAAAAA:Eggk2DzQ03CEzwqHn9LVoUNd_HQWshUbsnNuG-7bzLmZuEYSa8kczhdQkoDf-n5MXrPnm-E4AQw)
- Efficient and accurate road crack detection technology based on YOLOv8-ES
[Paper](https://link.springer.com/article/10.1007/s43684-025-00091-3)
- Road damage detection based on improved YOLO algorithm
[Paper](https://www.nature.com/articles/s41598-025-14461-7)
- A Novel YOLO Algorithm Integrating Attention Mechanisms and Fuzzy Information for Pavement Crack Detection
[Paper](https://link.springer.com/article/10.1007/s44196-025-00894-5)
- A non-destructive automatic pavement damage detection scheme based on end-to-end neural networks with multi-level attention mechanism
[Paper](https://www.sciencedirect.com/science/article/pii/S0952197625012473?casa_token=Dqsbf8PyoUAAAAAA:dhmfLlao9f_G5Dx1skGBTXY-KwZbCSiNfOLgTmbHjGlHiPKoT7t22lqvJ6kJkEtYNbEwd_4kaAI6)
- Optimizing YOLO models for high-accuracy automated detection and classification of road surface distresses
[Paper](https://link.springer.com/article/10.1007/s41062-025-02191-8)
- RLD-Net: an enhanced deep learning model for accurate pavement distress detection using UAV captured images
[Paper](https://link.springer.com/article/10.1007/s41939-025-00950-9)
- YOLOv11-CAFM model in ground penetrating radar image for pavement distress detection and optimization study
[Paper](https://www.sciencedirect.com/science/article/pii/S0950061825020586?casa_token=siBwoo6swQAAAAAA:kRAzIaNVyhkmmMQCXVj8v-M32flnrFQeCpWZ9HwyfSOdjpDPvcFNzpgBRLHUzix3zb3l-pUydwi-)
- Detection of Crack Sealant in the Pretreatment Process of Hot In-Place Recycling of Asphalt Pavement via Deep Learning Method
[Paper](https://www.mdpi.com/1424-8220/25/11/3373)
- Deep Learning Network Model for Road Pavement Damage Detection Based on YOLOv8s-GES
[Paper](https://journals.sagepub.com/doi/full/10.1177/03611981241312224?casa_token=3lReuJmzUeQAAAAA%3A68KoyIiwVxtU4gcFp0AMzI0FLeXkoniqCUqyGH1v1fN_q1x7tLvHoMyVs__TyTz97TmOtOiiNOD-k6I)
- Crack-MsCGA: A Deep Learning Network with Multi-Scale Attention for Pavement Crack Detection
[Paper](https://www.mdpi.com/1424-8220/25/8/2446)
- Automated Detection of Pedestrian and Bicycle Lanes from High-Resolution Aerial Images by Integrating Image Processing and Artificial Intelligence (AI) Techniques
[Paper](https://www.mdpi.com/2220-9964/14/4/135)
- Condition Assessment of Low-Volume Roads in Norway: A Deep Learning Approach for Automatic Assessment at Network Level
[Paper](https://link.springer.com/article/10.1007/s42947-025-00603-7)
- Modified YOLOv8 for automated detection and identification towards highway pavement distress
[Paper](https://www.sciencedirect.com/science/article/pii/S0950061825035792?casa_token=euEwu1mn0K0AAAAA:ArdI1_DpYccQ9GIJusU3cn_uGqixXi4D22cVJGeK8pFN4lHmDS5WPutXZHhtcGM2Jxor9pblkuMy)
- Research on Asphalt Pavement Surface Distress Detection Technology Coupling Deep Learning and Object Detection Algorithms
[Paper](https://www.mdpi.com/2412-3811/10/4/72)
- Failure Analysis of Flexible Pavement and Preventive Measures
[Paper](https://link.springer.com/article/10.1007/s11668-025-02150-6)
- Impact of Image Preprocessing and Crack Type Distribution on YOLOv8-Based Road Crack Detection
[Paper](https://www.mdpi.com/1424-8220/25/7/2180)
- Detection of Flexible Pavement Surface Cracks in Coastal Regions Using Deep Learning and 2D/3D Images
[Paper](https://www.mdpi.com/1424-8220/25/4/1145)
- Enhancing autonomous pavement crack detection: Optimizing YOLOv5s algorithm with advanced deep learning techniques
[Paper](https://www.sciencedirect.com/science/article/pii/S026322412401488X)
- EGY_PDD: a comprehensive multi-sensor benchmark dataset for accurate pavement distress detection and classification
[Paper](https://link.springer.com/article/10.1007/s11042-025-20700-w)
- Deep Learning-Based Road Defect Detection Using an Improved YOLOv8 Model
[Paper](https://www.spiedigitallibrary.org/conference-proceedings-of-spie/13510/135100Q/Deep-learning-based-road-defect-detection-using-an-improved-YOLOv8/10.1117/12.3057869.short)
- OBC-YOLOv8: an improved road damage detection model based on YOLOv8
[Paper](https://peerj.com/articles/cs-2593/)
- Automated Detection and Severity Assessment of Asphalt Pavement Distress Using YOLOv8: A Deep Learning Approach
[Paper](https://link.springer.com/article/10.1007/s42947-025-00584-7)
- Edge intelligent vision for road disease detection
[Paper](https://www.spiedigitallibrary.org/conference-proceedings-of-spie/13645/136450F/Edge-intelligent-vision-for-road-disease-detection/10.1117/12.3059271.short)
- Investigation of Attention Mechanism-Enhanced Method for the Detection of Pavement Cracks
[Paper](https://www.proquest.com/docview/3229497955?pq-origsite=gscholar&fromopenview=true&sourcetype=Scholarly%20Journals)
- Pavement Damage Detection Based on Embedded Design and Computer Vision
[Paper](https://link.springer.com/article/10.1007/s42947-025-00583-8)
- Road Failures Detection System
[Paper](https://link.springer.com/chapter/10.1007/978-981-97-9262-7_54)
- Improved Asphalt Pavement Crack Detection Model Based on Shuffle Attention and Feature Fusion
[Paper](https://onlinelibrary.wiley.com/doi/full/10.1155/atr/7427074)
- A Novel Road Crack Detection Method Based on the YOLO Algorithm
[Paper](https://www.mdpi.com/2076-3417/15/23/12354)
- Automated framework for evaluating asphalt pavement construction using UAV imagery
[Paper](https://www.sciencedirect.com/science/article/pii/S0926580525005382?casa_token=fvv6amOOYGcAAAAA:B6XnqAOkuL9eXpb8p4S3_OATTLFCtghiQmk4WT0hyrCSbg235hT-hP_ckSftd_ReVDUiBFxEyfO4)
- Cascaded deep learning framework for pavement crack detection, segmentation, and location-aware feature extraction
[Paper](https://www.sciencedirect.com/science/article/pii/S0926580525005291?casa_token=3vYz4fwu6LoAAAAA:HrZbnsPsLqzPZBS_WwouLvVsIl7aNsymUuFUHBu5SqWrE58na1Uh7tmR3_mqOG0AprxdNbLc_NGt)


> 2024
- Multi-Object Detection for Daily Road Maintenance Inspection With UAV Based on Improved YOLOv8
[Paper](https://ieeexplore.ieee.org/abstract/document/10633267)
- Image Enhancement Method Utilizing YOLO Models to Recognize Road Markings at Night
[Paper](https://ieeexplore.ieee.org/abstract/document/10630821)
- A Novel Approach for Shadow Removel and Pavement Crack Detection Using Deep Learning
[Paper](https://ieeexplore.ieee.org/abstract/document/10527997?casa_token=-SymeSwmDl0AAAAA:21JMS0u54WzY5QZjX2v1lXdc77i0sSEQZB2YCQSKmJPjmjyy7juphimeVB8KAtUepNTV_65x2Ds)
- Adaptive & Fine-Grained Domain Adaptation for Pavement Crack Segmentation using YOLOv8 Learning Framework
[Paper](https://ieeexplore.ieee.org/abstract/document/10533476)
- Deep Learning-Based Road Pavement Inspection by Integrating Visual Information and IMU
[Paper](https://doi.org/10.3390/info15040239)
- Research on the Key Technology of Intelligent Road Detection and Maintenance Special Vehicle Based on Deep Learning
[Paper](https://ieeexplore.ieee.org/abstract/document/10709719?casa_token=9sO9SOSMMHMAAAAA:puOArq23x4oTXP4PdGwZ-BFbGLEoKCbg9_aQ8dDhag8Ue2dkm5XlRvrnQ4jIRGDnDNAc35z5Za0)
- Pavement Defect Detection Based on Deep Learning
[Paper](https://ieeexplore.ieee.org/abstract/document/10587980?casa_token=o8nMbpCEEQAAAAAA:k_N-7UI5Xavl0CW9X2z_5KyxT3k1GhUDSHgVUPHBWcdAelahmQBQSVYlQfI_sBNvSWYx2YyHoDY)
- Automated Pavement Condition Index Assessment with Deep Learning and Image Analysis: An End-to-End Approach
[Paper](https://doi.org/10.3390/s24072333)
- A data-centric strategy to improve performance of automatic pavement defects detection
[Paper](https://doi.org/10.1016/j.autcon.2024.105334)
- Promoting Automatic Detection of Road Damage: A High-Resolution Dataset, a New Approach, and a New Evaluation Criterion
[Paper](https://ieeexplore.ieee.org/abstract/document/10478836?casa_token=axp7sR6t_QYAAAAA:XHGCgY3iPSB_ZxCqu6MlWjp4lEyzBTXyuAJ401rYtwbEbxoB0wh2gDsTPghVwYKq8vw7F5nbsnQ)
- A Fused Deep Learning Expert System for Road Damage Detection and Size Analysis Using YOLO9tr and Depth Estimation
[Paper](https://ieeexplore.ieee.org/abstract/document/10871286?casa_token=ub2TO05u3dQAAAAA:4GFbitwfIeO0gmHK_fjt6YA1tUitjZAqQ_3kWnOIZsziJvm8zsN8BgNFQEBuwon26zEtKaTJpas)
- Pavement crack instance segmentation using YOLOv7-WMF with connected feature fusion
[Paper](https://doi.org/10.1016/j.autcon.2024.105331)
- Automatic Detection of Pavement Marking Defects in Road Inspection Images Using Deep Learning
[Paper](https://doi.org/10.1061/JPCFEV.CFENG-4619)
- Automated detection and quantification of pavement cracking around manhole
[Paper](https://doi.org/10.1016/j.engappai.2023.107778)
- A Pavement Crack Detection Method via Deep Learning and a Binocular-Vision-Based Unmanned Aerial Vehicle
[Paper](https://doi.org/10.3390/app14051778)
- A Pavement Crack Detection and Evaluation Framework for a UAV Inspection System Based on Deep Learning
[Paper](https://doi.org/10.3390/app14031157)
- Automated Pavement Distress Detection and Classification Using YOLO-Based Deep Learning Models
[Paper](https://doi.org/10.15866/irece.v15i5.25213)
- Research and optimization of YOLO-based method for automatic pavement defect detection
[Paper](https://doi.org/10.3934/ERA.2024078)
- Detection of Road Cracks and Pavement Conditions Index Estimate Based on YOLOv5
[Paper](https://doi.org/10.1061/9780784485255.036)
- An end-to-end computer vision system based on deep learning for pavement distress detection and quantification
[Paper](https://doi.org/10.1016/j.conbuildmat.2024.135036)
- Asphalt Pavement Damage Detection through Deep Learning Technique and Cost-Effective Equipment: A Case Study in Urban Roads Crossed by Tramway Lines
[Paper](https://doi.org/10.3390/infrastructures9020034)
- YOLOv8-PCD: a pavement crack detection method based on enhanced feature fusion
[Paper](https://doi.org/10.1117/12.3054712)
- Automatic Pavement Distress Detection Using a Semantics-Aided Deep Learning Method
[Paper](https://doi.org/10.1061/9780784485484.280)
- Highway Pavement Repair Detection and Length Calculation Based on Deep Learning and Least Squares
[Paper](https://doi.org/10.1061/9780784485484.283)
- Pothole detection and dimension estimation by deep learning
[Paper](https://doi.org/10.1088/1755-1315/1326/1/012100)
- Road Defect Detection Based on Yolov5 Algorithm
[Paper](https://doi.org/10.1007/978-981-99-9243-0_48)
- Pavement Defect Detection Method Based on Deep Learning
[Paper](https://doi.org/10.1007/978-981-99-9243-0_49)
- Automated Distress Detection and Measurement in Urban Asphalt Pavements Using Deep Learning
[Paper](https://doi.org/10.1061/9780784485231.058)
- CrackYOLO: Rural Pavement Distress Detection Model with Complex Scenarios
[Paper](https://doi.org/10.3390/electronics13020312)
- Pavement distress instance segmentation using deep neural networks and low-cost sensors
[Paper](https://doi.org/10.1007/s41062-023-01308-1)
- Image Recognition of Pavement Cracks in Autonomous Driving Scenarios Based on Deep Learning
[Paper](https://ieeexplore.ieee.org/abstract/document/10603537?casa_token=hUc9v7oM3NoAAAAA:QOUJpirfTzL81Go802OZFYRP46BZXVLIXknA3ipkwAP5D25U5AK4gbpKX-9dwUTafViDaXiQqpk)
- Research on Pavement Distress Detection Method Based on Deep Learning
[Paper](https://ieeexplore.ieee.org/abstract/document/10603981?casa_token=V8iNEPNYzYoAAAAA:a82tXP6kzfFC99wcvfqsL0S_HYCwuwnmA4LzFBtHu1HA2oq6AkGTB_CcMShiZPqxP9RHT8g2uus)
- Jetson nano based YOLOV5 deep learning pavement pothole detection
[Paper](https://ieeexplore.ieee.org/abstract/document/10603466?casa_token=jXuAw3n52AsAAAAA:rG5GuhDvdPS8tJmqhydlIT_NpfqCNU0ZczXSZZ2t7FJqJumwcFFWXKFsPMzVjrikd5r5uzaoiOg)
- Research on Asphalt Pavement Crack Detection using YOLOv5 Model
[Paper](https://ieeexplore.ieee.org/abstract/document/10548495)
- Automated Pavement Cracks Detection and Classification Using Deep Learning
[Paper](https://ieeexplore.ieee.org/abstract/document/10586098?casa_token=N3Iigy85YjgAAAAA:8onrD0kbQeSpcGzxZhF5CRdY1LFsh-lgeIfzFhfK7VzR6aTFbLyR8qcYnOLIvsiA8574DR6DIvg)
- Research on Pavement Distress Detection in UAV Images Based on Deep Learning
[Paper](https://ieeexplore.ieee.org/abstract/document/10754129?casa_token=bzjDT3EkpmYAAAAA:e4gVP3B7xnJgZhko5DDFA2d1TXXVE9vZRvr3-ILtvSBMio0Y9YWV_zncv6rvN1yzEwQ4AJT7hSs)
- Enhanced Real-time Pavement Damage Analysis: Integrating CNN Edge Detection with YOLO for Accurate Classification
[Paper](https://ieeexplore.ieee.org/abstract/document/10872448?casa_token=XZWoR6p4100AAAAA:xSJfaoCWgxC0bJ6EtqIhaFvwW1fh8K6yjU6zkwjzdTkhGK9dCADCZW1KQ4C0tIpONFs_6oxzaQA)
- Research on YOLOv5s Improved Algorithm for Pavement Crack Detection in Complex Environments
[Paper](https://ieeexplore.ieee.org/abstract/document/10658653)
- SRD-YOLO: A YOLO Framework for Small-Target Pavement Distress Detection
[Paper](https://ieeexplore.ieee.org/abstract/document/10730696?casa_token=YUz-K9SM5aUAAAAA:HRbznzeociEeJxB88P9kUQOQYmeJIUijyW_mrMMC4Bsnjp0WnYnXqq1zAegVD2SHJe5VYjXBN_0)
- Deep Learning for Pothole Detection: Exploring YOLO V8 Algorithm's Performance in Pavement Detection
[Paper](https://ieeexplore.ieee.org/abstract/document/10690953?casa_token=RyWWvrEeR4YAAAAA:E9U73fVw_wj9HktujrFlcGhZfUYm-Wi9DSlL8judw37DAoOsqogUyhyzDzCdGcwYAHb4Qsy3rYo)
- Segregation Method for Pothole and Manhole Features Segmented in Pavement Smartphone Images Through Deep Learning
[Paper](https://ieeexplore.ieee.org/abstract/document/10869597)
- Pavement Damage Detection Based on Improved YOLOv5 Model
[Paper](https://ieeexplore.ieee.org/abstract/document/10673347?casa_token=9JweDlPF2AIAAAAA:CR3Y7dy3X4lHC2qiivbyS4dn9oXhkcRXKbQo0c6hRVn1DIcgZiTxAx2Pb9xxg_ZTyY-hEKBVb78)
- Research on road crack detection in complex background based on MFF-YOLO
[Paper](https://ieeexplore.ieee.org/abstract/document/10498814?casa_token=RVYbdP09bOwAAAAA:z65MKuAaEPVd3WJnJkPV_mHL8pqgFzYRojZO3iFluMF62fn68tT3YS07V1xRD3dNPyQSS4TXB_8)
- A Deep Learning Approach for Pothole Detection Using Yolov8 Model
[Paper](https://ieeexplore.ieee.org/abstract/document/10893665?casa_token=8_ZsbAoYMasAAAAA:tN-AfnCiABAOiNXgKlReUYELKrD1i9iIZXsnwrrfluGBysKSdTUEhTXgFU60oDl36XaCdoo0_4o)
- Detection of Asphalt Pavement Cracks with YOLO Architectures from Unmanned Aerial Vehicle Images
[Paper](https://ieeexplore.ieee.org/abstract/document/10601031)
- Road Pavement Crack Detection Algorithm Based on Vehicle Panoramic Image
[Paper](https://ieeexplore.ieee.org/abstract/document/10762020?casa_token=KbILt4NYGywAAAAA:3ZZSvoXICZ6ZDr4oLwDmCK-xTU7r2vmtS-eDKs41OdhUG2BQ7ziNUhZuF3oLzueehxeS2aiR5DA)
- Research on Road Disease Detection Algorithm Based on Improved YOLOv5s
[Paper](https://ieeexplore.ieee.org/abstract/document/10704313?casa_token=kEGuNawF4PQAAAAA:0EwbIAMRA4nYu9ug7O1JCjn7n_G8NDfPG-wpESrSJBCCKA3ZoQ8qVdDnA9D_cBCWTKTgxztSzYQ)
- Pavement Defect Detection Algorithm Based on Improved YOLOv7 Complex Background
[Paper](https://ieeexplore.ieee.org/abstract/document/10445452)
- Research on Urban Road Pavement Distress Detection System Based on Improved YOLOv4
[Paper](https://ieeexplore.ieee.org/abstract/document/10594256?casa_token=VO47Gwm2m3UAAAAA:6wi7KRzTBzrDsvSHZsCZa3hSv2qUaEuhAdkkyMi0rkMuvS1vE_Km7s0aHkZuja5_BlkbrkeuOK8)
- Improved YOLOv5 for Pavement Patch Detection Using Deformable Convolution and Bidirectional Feature Pyramid Network
[Paper](https://ieeexplore.ieee.org/abstract/document/10795686?casa_token=2WLu0dsSKeYAAAAA:rIcoqOP-gllLx4D3D6v1iOK5Rdnm1zv3oCr7A4zFuGhBhKc8_aVqNF5jB4TMtSnFkHbqDGcYaNo)
- Road Damage Dataset Evaluation Using YOLOv8 for Road Inspection System
[Paper](https://ieeexplore.ieee.org/abstract/document/10569208)
- Crack Detection on Asphalt Road in Malaysia using UAV Images and YOLOv4
[Paper](https://ieeexplore.ieee.org/abstract/document/10696027?casa_token=XJ0i5Mbo0moAAAAA:dzq1GZZZ1WxN__be9Wx_GuSFBe3jZL09l6BH9xNEUV3kLSGPbkTC_Zgt6Ezbsdeg1KWWg7KdpvM)
- YOLOv8-LSD: Improved YOLOv8 Focused on Small Target Information Extraction for Road Damage Detection
[Paper](https://ieeexplore.ieee.org/abstract/document/10669675?casa_token=YN94Mt6Dis0AAAAA:se8em70H9KtIf8ioBkw5uzp6R3UqAC65aZm_nGMyQEJaLCpwEwrFYI5EsT59MJT33uREiVTZ_DY)
- Research on high-precision recognition model for multi-scene asphalt pavement distresses based on deep learning
[Paper](https://www.nature.com/articles/s41598-024-77173-4)
- A New Artificial Intelligence-based Method for Detecting Pavement Distresses
[Paper](https://dl.acm.org/doi/abs/10.1145/3695080.3695121)
- Intelligent detection and mileage positioning of multiple distresses using two-step deep learning
[Paper](https://www.sciencedirect.com/science/article/pii/S0926580524003790?casa_token=SdnrsVnQR2sAAAAA:8rc0b6IgfWU_wtTMpd9b2lvkynFAtmevsd-EH4pyG6edN3hddnQS2M9cqxCd2kaux8IEerO9128c)
- An Automated Method for Pavement Surface Distress Evaluation
[Paper](https://isprs-archives.copernicus.org/articles/XLVIII-M-4-2024/47/2024/isprs-archives-XLVIII-M-4-2024-47-2024.html)
- Classification of different size of potholes based on surface area using convolutional neural network
[Paper](https://link.springer.com/article/10.1007/s42452-024-06207-3)
- Automated detection of pavement distress based on enhanced YOLOv8 and synthetic data with textured background modeling
[Paper](https://www.sciencedirect.com/science/article/pii/S2214391224001259?casa_token=GcAKeyjMNqYAAAAA:LaLJeJp4g-shHaKeJnQ09erxVJbXfeRs5in9l7XHpGBdOw8ml8S-MqO2sPFes5A1iJ2EqpI6Wjwd)
- Pavement distress detection based on improved feature fusion network
[Paper](https://www.sciencedirect.com/science/article/pii/S0263224124010042?casa_token=jldfTXHqKncAAAAA:X_ao8WOiZ0dhnvd6cun1i9ptMzpI1V1kjxn7Ey1u8VXLmOQnEDTodbKYb6dY6zZY354lgCuMgn49)
- Research on automatic pavement crack identification Based on improved YOLOv8
[Paper](https://link.springer.com/article/10.1007/s12008-024-01769-3)
- Pavement Distress Detection Using Image Processing from Unmanned Aerial Vehicle Data
[Paper](https://link.springer.com/chapter/10.1007/978-981-97-7300-8_13)
- Deep Learning Based Image Detection Model for Pavement Cracks and Potholes
[Paper](https://dl.acm.org/doi/full/10.1145/3705927.3705928)

> 2023
- DMF-Net: A Dual-Encoding Multi-Scale Fusion Network for Pavement Crack Detection
[Paper](https://ieeexplore.ieee.org/abstract/document/10339173?casa_token=PJQUqRP9vc8AAAAA:ifCFNx__LE50A0TSCW-OfW_HGMYz6vBwOEwvcycVQHJdzlFrsrnv6QJ9fAaPc1Nm8tptImrkNuA)
[Github](https://github.com/Bsl1/DMFNet.git)
- An efficient method of pavement distress detection based on improved YOLOv7
[Paper](https://doi.org/10.1088/1361-6501/ace929)
- Automated Pavement Crack Detection with Deep Learning Methods: What Are the Main Factors and How to Improve the Performance?
[Paper](https://doi.org/10.1177/03611981231161358)
- Improved YOLOv5-Based Real-Time Road Pavement Damage Detection in Road Infrastructure Management
[Paper](https://doi.org/10.3390/a16090452)
- Road Condition Monitoring Using Vehicle Built-in Cameras and GPS Sensors: A Deep Learning Approach
[Paper](https://doi.org/10.3390/vehicles5030051)
- Damage Detection and Localization of Bridge Deck Pavement Based on Deep Learning
[Paper](https://doi.org/10.3390/s23115138)
- YOLOv5s-M: A deep learning network model for road pavement damage detection from urban street-view imagery
[Paper](https://doi.org/10.1016/j.jag.2023.103335)
- Modeling automatic pavement crack object detection and pixel-level segmentation
[Paper](https://doi.org/10.1016/j.autcon.2023.104840)
- A System for the Automatic Detection and Evaluation of the Runway Surface Cracks Obtained by Unmanned Aerial Vehicle Imagery Using Deep Convolutional Neural Networks
[Paper](https://doi.org/10.3390/app13106000)
- Pavement Distress Identification Based on Computer Vision and Controller Area Network (CAN) Sensor Models
[Paper](https://doi.org/10.3390/su15086438)
- Automated Distress Detection, Classification and Measurement for Asphalt Urban Pavements Using YOLO †
[Paper](https://doi.org/10.3390/engproc2023036058)
- A Comparative Study of YOLO V4 and V5 Architectures on Pavement Cracks Using Region-Based Detection
[Paper](https://doi.org/10.1007/978-3-031-44355-8_4)
- Research on Crack Identification of Highway Asphalt Pavement Based on Deep Learning
[Paper](https://doi.org/10.1007/978-981-99-5844-3_41)
- Optimizing Pothole Detection in Pavements: A Comparative Analysis of Deep Learning Models †
[Paper](https://doi.org/10.3390/engproc2023036011)
- Identify Faults in Road Structure Zones with Deep Learning
[Paper](https://doi.org/10.33168/JSMS.2023.0104)
- Road Deterioration detection: A Machine Learning-Based System for Automated Pavement Crack Identification and Analysis
[Paper](https://ieeexplore.ieee.org/abstract/document/10391802?casa_token=RWm_G52FcL8AAAAA:x_RuPs7-fVWwtjj2eVP7Elc_gmnrPj6m6SRimuqWV_1Bgskrwu00bOQIOjCZWGfPigitVgqKdIc)
- Deep Domain Adaptation for Pavement Crack Detection
[Paper](https://ieeexplore.ieee.org/abstract/document/9968294?casa_token=lRDZGfV0KT0AAAAA:baWKeWOtgv5r6z5OxW546UqVqysUXkDMNfrvyVmDpM9IM7Pdi1GGE2miZCE5Q6IS0fqtolue584)
- Efficient Pavement Crack Detection in Drone Images using Deep Neural Networks
[Paper](https://ieeexplore.ieee.org/abstract/document/10049911?casa_token=gAH2gP32D0wAAAAA:godWk915evlvs6xmBEGVRbwixmQI4o9Z0qBsKEmED9q91uYVCvGHdu7bjReiPCnNFEI-l9IMU8U)
- Detection of asphalt roads degradation using Deep Learning applied to Unmanned Aerial Vehicle imagery
[Paper](https://ieeexplore.ieee.org/abstract/document/10396763?casa_token=pDxopb2EcfsAAAAA:S2lewpwf0huhx6fYexNFe6DK-Rylr4w9ptR7oLw6AiiAYW3ys6-X9QMStQbJHSCoQnvo0WLXmeM)
- Pavement Diseases Detection Using Improved YOLOv5
[Paper](https://ieeexplore.ieee.org/abstract/document/10216072?casa_token=q8JCkoD9MZ4AAAAA:yBBsQBeRNzSWI5ui7TZA6Fxqsd5LdvLNMwWUwD7RL0esAGmCTh_aSi0E2LwV6BEgMOq_tJQVPyA)
- A Comparison of Road Damage Detection Based on YOLOv8
[Paper](https://ieeexplore.ieee.org/abstract/document/10327993?casa_token=umz7qJKbRbYAAAAA:drvTO0BkRsHdEJZXTNH0XKdMaE4y0L__AvbplZk_0cVxzweCHWRxg6uS6nhQRjdvEmvREqYGBFc)
- Lane Detection Using Deep Learning for Rainy Conditions
[Paper](https://ieeexplore.ieee.org/abstract/document/10246071?casa_token=aL2d_wpRwa4AAAAA:Qhm-kXWE965whX-eHY_xjfNcxZ0dqTMuicwh1bziVFahBXmc7IkkXSt2qh1A-gIR4_a0Bt0kR-U)
- A Pavement Cracks detection algorithm based on CCA-YOLOv5s
[Paper](https://ieeexplore.ieee.org/abstract/document/10327095?casa_token=ozQhIYLDVyUAAAAA:DAU31Sb_ap3pscxgPXfUOeH_Wp5jNGe5P-JhMf_JWoZJZvJMtznI5YuIYPWddPGpjkWOu_PiWas)
- Pavement Cracks Coupled With Shadows: A New Shadow-Crack Dataset and A Shadow-Removal-Oriented Crack Detection Approach
[Paper](https://ieeexplore.ieee.org/abstract/document/10153729?casa_token=-jGwaowFducAAAAA:oEyEwwhplKlyVYq6sWMFytQy8H2TB0lrSsPyZjrB_vrYNMpHiq00oIzHNxCxAEW-I2TzQE2lCWc)
- Pavement crack identification and detection based on multi-task learning
[Paper](https://ieeexplore.ieee.org/abstract/document/10090657?casa_token=C2XzYwahbSoAAAAA:uvRRCJTTgA-F1UWqf9-PE0L51huNXRMd1NULVlANisfniogOf2adrmlvP7wSLPLjEbeZ8nbWIwE)
- Utilising Convolutional Neural Networks for Pavement Distress Classification and Detection
[Paper](https://ieeexplore.ieee.org/abstract/document/10391401?casa_token=0DG4C8m5UzEAAAAA:2vm5Avt54qO2F62jDCj63sMwayPEOifMbuqZ8EzMu0DCqZqUn2rT50GUk5r-1_hHHXJp5KlYaNQ)
- Improved YOLOV5-Based UAV Pavement Crack Detection
[Paper](https://ieeexplore.ieee.org/abstract/document/10144553?casa_token=syPkzPx0uWwAAAAA:az48DQbofS9L3e_Z40567_GG5t30Q4telHAwx-U0nJYldF4lUK4ihyhpPl3VfvJmoATf3pHFdrw)
- Pavement Pothole Detection Algorithm based on GCS-YOLOv5s
[Paper](https://ieeexplore.ieee.org/abstract/document/10450895?casa_token=wYcmTQio5m4AAAAA:it6_DjOfBD1-ZlkOIjSPLU-T5Be9jREpAfcwrUVEsJUpgb39LpLcKqKOHJYCs5gUrwItjB1NnPU)
- RoaDSaVe: A Robust Lane Detection Method Based on Validity Borrowing From Reliable Lines
[Paper](https://ieeexplore.ieee.org/abstract/document/10137425?casa_token=UOV2M3BWHzIAAAAA:6vrF07G_Ix1P49KLfLoH5ejYwpwCRJVTbnFetvFilfUSpH581RQ-qxxuI674Yi9VWyGN5tkXtxM)
- Contrast Limited Adaptive Histogram Equalization for Recognizing Road Marking at Night Based on Yolo Models
[Paper](https://ieeexplore.ieee.org/abstract/document/10232983)

> 2022
- Empirical Study of the Performance of Object Detection Methods on Road Marking Dataset
[Paper](https://ieeexplore.ieee.org/abstract/document/10013909)
- The Application of a Pavement Distress Detection Method Based on FS-Net
[Paper](https://doi.org/10.3390/su14052715)
- Automatic Defect Detection of Pavement Diseases
[Paper](https://doi.org/10.3390/rs14194836)
- A Real-time Detection Algorithm Based on Nanodet for Pavement Cracks by Incorporating Attention Mechanism
[Paper](https://ieeexplore.ieee.org/abstract/document/10042517)
- Deep Learning for Automatic Road Marking Detection with Yolov5
[Paper](https://ieeexplore.ieee.org/abstract/document/9941313?casa_token=HNCOBLVlDrMAAAAA:708nYtrCucEOIabM9zHZyW07uYMxN4YNAQQxHELRNQEekD9BzyoKdtEo1viItL2nXgz_GXmtC9s)
- Detection of Pothole for Repair Works of Asphalt Flexible Pavement Optimization using YOLO
[Paper](https://doi.org/10.1063/5.0109961)
- An Exploration of Recent Intelligent Image Analysis Techniques for Visual Pavement Surface Condition Assessment
[Paper](https://doi.org/10.3390/s22229019)
- Automatic Pavement Crack Detection Fusing Attention Mechanism
[Paper](https://doi.org/10.3390/electronics11213622)
- Three-Stage Pavement Crack Localization and Segmentation Algorithm Based on Digital Image Processing and Deep Learning Techniques
[Paper](https://doi.org/10.3390/s22218459)
- Flexible and stone pavements distress detection and measurement by deep learning and low-cost detection devices
[Paper](https://doi.org/10.1016/j.engfailanal.2022.106714)
- Identification of Potholes using Yolov4 and Darknet
[Paper](https://ieeexplore.ieee.org/abstract/document/10094441?casa_token=qu6UP5YpP34AAAAA:FKPzwUw1i1wS8EprGWIfWHs_sz4Fesfa5YMgpveY6ZAyQhMie32NFpkWrs-4n8POWRh0lK4sTzQ)
- An Efficient Method for Detecting Asphalt Pavement Cracks and Sealed Cracks Based on a Deep Data-Driven Model
[Paper](https://doi.org/10.3390/app121910089)
- Performance Analysis of the YOLOv4 Algorithm for Pavement Damage Image Detection with Different Embedding Positions of CBAM Modules
[Paper](https://doi.org/10.3390/app121910180)
- Crack Detection and Measurement Using PTZ Camera-Based Image Processing Method on Expressways
[Paper](https://doi.org/10.1061/JPEODX.0000390)
- Identify Faults in Road Structure Zones with Deep Learning
[Paper](https://doi.org/10.33168/JSMS.2022.0611)
- A Depth Camera-Based Intelligent Method for Identifying and Quantifying Pavement Diseases
[Paper](https://doi.org/10.1155/2022/4992321)
- A Pavement Distress Detection Method Based on Yolov5 Model
[Paper](https://ieeexplore.ieee.org/abstract/document/9902579?casa_token=ZFqlPx0Nzj8AAAAA:PtQomorsLcErA-tewnqgs60ooPFDAO-NHiJaS8FTJBsc6IAB9hllapw4TZqhr0feKfbgZJwR5cs)
- SRODNet: Pavement Crack Detection Based on Deep Convolutional Neural Network and Shadow Removal
[Paper](https://ieeexplore.ieee.org/abstract/document/9907190?casa_token=E42nx7w_l8cAAAAA:gGhLRJ9ASexTS_JP-j3sydfiMbmEuf35y6XH4woxhhkxiXiLFWvH9_cNght-mTOmTa7S3pFM4Tk)
- Efficient pavement Distress Detection Based on Attention Fusion and Feature Integration
[Paper](https://ieeexplore.ieee.org/abstract/document/9808532?casa_token=FEnLZ8KKhdAAAAAA:-5T3-2snOkgWZ8y8soGTPA0-ytSimITZ21gOfeUtuf7J_QZSpexUA5Su2VUARFgXJDd6Je7-uVY)
- Multi-Class Pavement Disease Recognition Using Object Detection and Segmentation
[Paper](https://ieeexplore.ieee.org/abstract/document/9926783?casa_token=C9z1M111kzQAAAAA:rSElfUg5Ys4I_QEnJC6pMg0YxjliN-bnhBkGbLM6cJU_QehY6uykuqpIi8KcTmFByJisSCdOBDQ)
- A Fractional Integral and Fractal Dimension-Based Deep Learning Approach for Pavement Crack Detection in Transportation Service Management
[Paper](https://ieeexplore.ieee.org/abstract/document/9852777?casa_token=PAVdIQyCFaUAAAAA:spirC2_O3LAx0zh3tOhydyU_c4LHSbFUKWW8o0g9OGvpB7wxrxHk9TokHUoCu6Zz9jH4i5d_gGA)
- Automatic Pavement Crack Detection Based on YOLOv5-AH
[Paper](https://ieeexplore.ieee.org/abstract/document/9907394?casa_token=Yz82GxBUh00AAAAA:u4-EKE2knZHJFWECUXIAQcTqGva6evuCIE-Zn4NQX5vo-8eZgbmRixkKgkn2E-yS0TBAk982dQE)
- An Automatic Pavement Crack Detection System with FocusCrack Dataset
[Paper](https://ieeexplore.ieee.org/abstract/document/10013000?casa_token=YB7x-Ak2rj8AAAAA:ZhmnnuJEv5Y8qBxCvGggs-xMNcIfASs9uDe7TwCqEo_T3OlymgNOqQO2jHgsYl8tgrJidyvpd9A)
- A Detection Method for Pavement Cracks Combining Object Detection and Attention Mechanism
[Paper](https://ieeexplore.ieee.org/abstract/document/9827988?casa_token=lvJvsu6MGpQAAAAA:EQp3TZ7HjEoyGtSY2xKhJ7ZMdjuXneWnaVmkvBLGqjytM_9k2lfpJPoGUCt2S3DzIVUVGEgzG1c)

> 2021
- DEFECT DETECTION ON ASPHALT PAVEMENT BY DEEP LEARNING
[Paper](https://doi.org/10.21660/2021.83.6153)
- Pavement Crack Detection Method of Street View Images Based on Deep Learning
[Paper](https://doi.org/10.1088/1742-6596/1952/2/022043)
- Pavement Crack Detection Method Based on Deep Learning Models
[Paper](https://doi.org/10.1155/2021/5573590)
- Pavement crack detection based on deep learning
[Paper](https://ieeexplore.ieee.org/abstract/document/9602216?casa_token=ZNSeXA-8h8AAAAAA:rNLWfHVZcuIp7dHXryNRMJQxCDVui7jjUYe9J79LTvhvHnJCCva17k6l-OVuzIVxaupRXWsF7CU)
- ResNet neural network hyperparameter tuning for Rigid Pavement Failure Assessment
[Paper](https://ieeexplore.ieee.org/abstract/document/9465547?casa_token=7McW47ta-80AAAAA:_xkYu4oJ-nb0hyK8hPMDl1fMW8LC27JsqvoTNU2koTrDFap17UN-FkPXCWqvMnPXhc1caaQxQns)
- PTZ Camera-Based Image Processing for Automatic Crack Size Measurement in Expressways
[Paper](https://ieeexplore.ieee.org/abstract/document/9535514?casa_token=oj5C_YurSwkAAAAA:OCothXXw1c1fcgoBF37HPGTMep3Tbf36-X9bdYfh4sioTxPJCxJ4mPk1QZWWi9Ifyrl56AiDpqw)
- Road Damage Evaluation via Stereo Camera and Deep Learning Neural Network
[Paper](https://ieeexplore.ieee.org/abstract/document/9438528)

> 2020
- Smart City Lane Detection for Autonomous Vehicle
[Paper](https://ieeexplore.ieee.org/abstract/document/9251187)
- Development of an automated visibility analysis framework for pavement markings based on the deep learning approach
[Paper](https://doi.org/10.3390/rs12223837)
- An architectural multi-agent system for a pavement monitoring system with pothole recognition in uav images
[Paper](https://doi.org/10.3390/s20216205)
- APLCNet: Automatic Pixel-Level Crack Detection Network Based on Instance Segmentation
[Paper](https://ieeexplore.ieee.org/abstract/document/9239304)


### U-Net
> 2025
- Algorithm for pixel-level concrete pavement crack segmentation based on an improved U-Net model
[Paper](https://www.nature.com/articles/s41598-025-91352-x)
- A deeply supervised attention network for pavement crack segmentation from unmanned aerial vehicle images
[Paper](https://iopscience.iop.org/article/10.1088/1361-6501/adf2cf/meta?casa_token=_1VAW1JGD5oAAAAA:r7dGL3Ck7o_H1Q01McSq3X78tVPbLlkKbTPkMGA42CM06TxhAGp1yM6Y7VVPD21kCZeyEAjMafwPfOnZ9gKlkKQ6q6Av1w)
- RepCrack: An efficient pavement crack segmentation method based on structural re-parameterization
[Paper](https://www.sciencedirect.com/science/article/pii/S095219762401950X)
- CrackMDM: Masked Modeling on DCT Domain for Efficient Pavement Crack Segmentation
[Paper](https://ieeexplore.ieee.org/abstract/document/11145882?casa_token=VmZjjRj0xY8AAAAA:HQ3glNwn0FwYqIe-mIFeE-VDJA9l7kf7etcrFpktkS_1fHVgfZnxje4NDox-qVNLWX4MXnjbLwk)
- Crack-MA: Automatic Pavement Crack Detection Based on Deep Learning
[Paper](https://ieeexplore.ieee.org/abstract/document/11220466?casa_token=ygdlCv-KJWsAAAAA:VchXjLVQUMrd_oCPDKnBBlcn54eJe3OhdqsG1emQQZZIr7fDrrnrcIbYnoiU-uUEDfNG48P0Sas)
- Research on Road Damage Segmentation Algorithm based on Improved U-Shaped Network
[Paper](https://ieeexplore.ieee.org/abstract/document/10934684?casa_token=djjwe_k-3SsAAAAA:MzsWD8I_TmzJlstUwfEwJ1JxxIiNcaWazZlk0AormDz7T6jyrW2c72XBwVRQiQsQN6I5t9BMmIg)
- AsphaltCrackNet: A Novel Architecture for Classifying Cracks in Asphalt Pavement
[Paper](https://ieeexplore.ieee.org/abstract/document/11199027)
- DAEENet: A novel Dual Attention based Edge Enhanced network for asphalt pavement deterioration detection and segmentation
[Paper](https://www.sciencedirect.com/science/article/pii/S2214509525012343)
- A novel enhanced pavement crack semantic segmentation method based on STEH-UNet model
[Paper](https://www.sciencedirect.com/science/article/pii/S0273117725013031?casa_token=P-hwP8w9iqUAAAAA:e6eQRSphrZ-pDMeC-i-kqaxtmt6DfKPmu5AuosDbAAacXF38VyKOl8FK_I9SlA6hU_garU8ZXfiO)
- A Deeply Supervised Convolutional Neural Network for Pavement Crack Detection and Pothole Detection with Multiscale Feature Fusion
[Paper](https://ieeexplore.ieee.org/document/11035805)
- RHCrackNet: Refined Hierarchical Feature Fusion and Enhancement Network for Pixel-Level Pavement Anomaly Detection
[Paper](https://ieeexplore.ieee.org/abstract/document/11002444)
- Efficient CrackUNet: hierarchical spatial-channel attention with multi-scale fusion for pavement and bridge crack segmentation
[Paper](https://iopscience.iop.org/article/10.1088/1402-4896/ae0eca/meta)
- An edge-enhanced U-shaped network with cross-spatial feature fusion and implicit attention upsampling for pavement crack segmentation
[Paper](https://link.springer.com/article/10.1007/s11760-025-05046-y)
- Research on Road Damage Segmentation Algorithm based on Improved U-Shaped Network
[Paper](https://ieeexplore.ieee.org/abstract/document/10934684?casa_token=0GU6FozECasAAAAA:WvSZXm62NSDxQG_yW4bN1hFRpUdiny-Lj0ND-bAt6VbJrWQ9DSi0YlxU6xw7gjacvRQlrkgDIh8)
- Scene classification-assisted deep learning for crack detection in asphalt pavements
[Paper](https://www.sciencedirect.com/science/article/pii/S2214509525008629)
- Research on pavement crack detection based on deep convolution and multi-scale feature fusion
[Paper](https://iopscience.iop.org/article/10.1088/2631-8695/ade94f/meta)
- HWCNet: A Semantic Segmentation Model for Highway Asphalt Pavement Cracks
[Paper](https://ascelibrary.org/doi/abs/10.1061/JPEODX.PVENG-1635?casa_token=KCxKccKlaZ0AAAAA:hBJxvOG0epLRj5s1Sf2xr2-i-25tw6tQMUra459YMrvG1W7WxBNdooi2YLMhcB0U-FU0f5jAfwbN)
- C2F-RMD: Automated Road Manhole Detection and Condition Assessment
[Paper](https://ascelibrary.org/doi/abs/10.1061/JPEODX.PVENG-1557?casa_token=QW5v3e3CN00AAAAA:MT11h9S6iKcgTF-seEVuWZQAkhU8sOmDs2L-tU8B5dITIsfFvCH8zy-mIgqADgz18znSFJtsIMP1)
- Comparison of Asphalt Pavement Crack Segmentation Based on Different Fusion Methods of RGB Images and Thermal Images
[Paper](https://ascelibrary.org/doi/abs/10.1061/JPEODX.PVENG-1747?casa_token=Mm094xCZV6UAAAAA:SIzUZxXiDN4dYUc-hxRTcrgnNh30Aw5WSie7H04lqVPE0Spz4dJSNKXQCefC24og7SfIICqTxc6H)
- DCMA-Net: A dual channel multi-scale feature attention network for crack image segmentation
[Paper](https://www.sciencedirect.com/science/article/pii/S0952197625004117?casa_token=vWMd4hpTTFQAAAAA:tS6U3BoTWmyJDWJGHnV_XFQZJpwMoPqg1AvpDKwG1YuUyMGCecXyB9zCkM5Fh30TklUFPznm3Jy-)
- Deep learning-based system for automated damage detection and quantification in concrete pavement
[Paper](https://www.sciencedirect.com/science/article/pii/S2590123025006243)
- Integrated pixel-level crack detection and quantification using an ensemble of advanced U-Net architectures
[Paper](https://www.sciencedirect.com/science/article/pii/S2590123024019698)
- Evaluation and optimization of image segmentation models in pavement crack detection
[Paper](https://www.spiedigitallibrary.org/conference-proceedings-of-spie/13486/1348624/Evaluation-and-optimization-of-image-segmentation-models-in-pavement-crack/10.1117/12.3055739.short)
- Potential pavement crack target and focus segmentation method using distraction mining strategy
[Paper](https://www.tandfonline.com/doi/abs/10.1080/10298436.2025.2518488?casa_token=g15_aBq6sIoAAAAA:UYtQaGUERLgaEzIXiKd1pam4l3Xx8wpdLbKS8uWxUIK7wqZzlYQ6cFvBWSPNM2AuNJmbP-KkpREPppw)
- Multi-scale feature fusion networks with frequency-domain attention and depth-wise convolution for pavement crack detection
[Paper](https://www.tandfonline.com/doi/abs/10.1080/10298436.2025.2518156?casa_token=taaROV8tDSgAAAAA:lSg39fbrjYrOjEET8RYbhBEZmUnj9yn5bLg2_LThdkv9CV3314_wNy71RzGyLWAC5XVZHmJpKIyTE-I)
- Accurate identification of pavement cracks based on an improved segmentation model
[Paper](https://www.tandfonline.com/doi/abs/10.1080/10298436.2025.2502440?casa_token=UeooFvJPGjQAAAAA:OzREfK9YO1ytbg7zQtr5ugWTImIytNIH5qjQr9ITcGAtPKGH3MbSbvsWD5NjOrjybFnZT9mbiDaeqR0)
- A U-Net-like full convolutional pavement crack segmentation network based on multi-layer feature fusion
[Paper](https://www.tandfonline.com/doi/abs/10.1080/10298436.2025.2508919?casa_token=RC3KLlP4b2wAAAAA:w7bRLJjj1xphFKZ7z0fK-j7eQM_Q29wA-k50jwlaXM5B6z8RF9uMfKH-mOaFSY5XRyX1_FF7d8o3OXQ)
- Deep convolutional neural network ensemble for pavement crack detection using high elevation UAV images
[Paper](https://www.tandfonline.com/doi/abs/10.1080/15732479.2023.2263441?casa_token=B2plowahQoAAAAAA:WL8ppIsGpwVlVBMlvrBzPHqEk44GKE4SdAVGe6QUsSjxOY82RaYsj1bAF4hMXAvIdPSh-Yio4XnjezA)

> 2024
- Encoder–decoder with pyramid region attention for pixel-level pavement crack recognition
[Paper](https://doi.org/10.1111/mice.13128)
- GGMNet: Pavement-Crack Detection Based on Global Context Awareness and Multi-Scale Fusion
[Paper](https://doi.org/10.3390/rs16101797)
- OUR-Net: A Multi-Frequency Network With Octave Max Unpooling and Octave Convolution Residual Block for Pavement Crack Segmentation
[Paper](https://ieeexplore.ieee.org/abstract/document/10542729)
- DepthCrackNet: A Deep Learning Model for Automatic Pavement Crack Detection
[Paper](https://www.mdpi.com/2313-433X/10/5/100)
- A multiscale enhanced pavement crack segmentation network coupling spectral and spatial information of UAV hyperspectral imagery
[Paper](https://doi.org/10.1016/j.jag.2024.103772)
- An attention-based progressive fusion network for pixelwise pavement crack detection
[Paper](https://doi.org/10.1016/j.measurement.2024.114159)
- Fine-grained damage detection of cement concrete pavement based on UAV remote sensing image segmentation and stitching
[Paper](https://doi.org/10.1016/j.measurement.2023.113844)
- The Effect of Visual Pavement Marking Properties on Deep Neural Network Detection Performance
[Paper](https://doi.org/10.1049/icp.2024.3323)
- UnderstAnding Bag of Tricks of Deep Learning-Based Semantic Segmentation in Pavement Crack Detection
[Paper](https://ieeexplore.ieee.org/abstract/document/10641520?casa_token=0MhbaGJ16-gAAAAA:MF140Q_UkiuCgSdWtFseaADEHIcsQ6XGkgloG8LoBd83-8RS_x6FG6slgyl3SNngCWOg6BWWVAU)
- Pavement Crack Segmentation Using an Attention-Based Deep Learning Model
[Paper](https://doi.org/10.1007/978-981-99-2345-8_75)
- CrackHAM: A Novel Automatic Crack Detection Network Based on U-Net for Asphalt Pavement
[Paper](https://ieeexplore.ieee.org/abstract/document/10398177)
- Enhancing Crack Detection in Pavements: Optimizing U-Net Convolutional Neural Network via Optuna
[Paper](https://ieeexplore.ieee.org/abstract/document/10928026?casa_token=uPOPZmttO9IAAAAA:F8nULfs6pVvSngTaxqertpZdYZTgMPrF-WtHUwbb99XbAWPIQjTvBU_RAwMGnQJuBfOrWNqpKIE)
- DSNet: A Novel Convolutional Neural Network Based on Improved Encoder-Decoder for Crack Segmentation of Asphalt Pavement
[Paper](https://ieeexplore.ieee.org/abstract/document/10875579?casa_token=Ddf59vyxyc8AAAAA:CqbcDOXtDewL43SSBXkq1dLFtpo2nU5Y_HMplFU2wexCQCtGKO3LbRG6EVtdcdGwtBRqquCAP0M)
- Improving Pavement Crack Segmentation Using Attention Mechanism and Self-gated Activation
[Paper](https://ieeexplore.ieee.org/abstract/document/10667187?casa_token=pi-SX7p-HOgAAAAA:hYH-_gFNWdz3O2s_qqoYvhuyGVJkHW3FKwf-WuKG-B0d-fp1XfaUjxbMs_xg-nYYs9JgWR0BtfY)
- Road Image Deblurring with Nonlinear Activation Free Network
[Paper](https://ieeexplore.ieee.org/abstract/document/10696495?casa_token=W6hjAr3bct4AAAAA:GxCPzKd3HAcVnywBLD-xxrRBBBvLXarsxf8Rz1DxxQTCWl1ZqK3eO9t1aOM_-Wq0b-wTJuYxD7g)
- AHC-Net: a road crack segmentation network based on dual attention mechanism and multi-feature fusion
[Paper](https://link.springer.com/article/10.1007/s11760-024-03234-w)
- Crack segmentation using discrete cosine transform in shadow environments
[Paper](https://www.sciencedirect.com/science/article/pii/S0926580524003820?casa_token=Q2HI_JPmlfwAAAAA:HXRqUPaYROB-plgpiu87wa8JIzT-N1IGY6_s-A7xeydW7gbfDr4rbxI28k3wBrLwoJgPXoB4v1ji)
- Lane Detection Method Based on Deformable Linear Convolution
[Paper](https://ieeexplore.ieee.org/abstract/document/10650782?casa_token=-C2ZuWm1aEwAAAAA:YYK-qTasiF3FDoVdZ14Rkpn7TeGpO0GGkkEc3iocz9GsmCM62iN-Vt_PGfrgnBu8KD6cDO4RH4g)
- Multi-class Road Defect Detection and Segmentation using Spatial and Channel-wise Attention for Autonomous Road Repairing
[Paper](https://ieeexplore.ieee.org/abstract/document/10611081?casa_token=W-mQiLabpAYAAAAA:3wVEAYAJEo8j1zNdJS1b3AoqrRqWQ1a-POCexvAjgTL-O2ofHfksR0s_yviK6siC4t4dP_eFKLU)
- Research on Crack Segmentation Method for Asphalt Pavement Based on UNet
[Paper](https://ieeexplore.ieee.org/abstract/document/10743293?casa_token=-pgCsJyoj3kAAAAA:NFKbpefKZ_0cMwqH3jXS1NcGE6e6tdD8IT32teow8CPWMcyE5aqJwaDLP-_ccWrvowtAR9wDdRI)
- A novel convolutional neural network for enhancing the continuity of pavement crack detection
[Paper](https://www.nature.com/articles/s41598-024-81119-1)
- Rs-net: Residual Sharp U-Net architecture for pavement crack segmentation and severity assessment
[Paper](https://link.springer.com/article/10.1186/s40537-024-00981-y)
- Automatic Pixel-Level Segmentation of Multiple Pavement Distresses and Surface Design Features with PDSNet II
[Paper](https://ascelibrary.org/doi/abs/10.1061/JCCEE5.CPENG-5894?casa_token=k8aoX6_5YusAAAAA:3k3TpdvOMhWE-h-Dm7P55W0Cx1mvFKrECN1zkK1jnfY7w-UTObdIz_EXVSVcJrZfYOPv7B3KmYYI)

> 2023
- Multiscale Attention Networks for Pavement Defect Detection
[Paper](https://ieeexplore.ieee.org/abstract/document/10192438?casa_token=wvSVfZCe5p4AAAAA:I-HhFn6jzSDhwioPmog5maryI47L7xkuYBfTCRzwlcniMMer7wbrrwbajzFiKBqbdRdPeSBodsA)
[Github](https://github.com/xtu502/pavement-defects)
- Automatic Detection of Road Cracks using EfficientNet with Residual U-Net-based Segmentation and YOLOv5-based Detection
[Paper](https://doi.org/10.17762/ijritcc.v11i4s.6310)
- An Integrated Method for Road Crack Segmentation and Surface Feature Quantification under Complex Backgrounds
[Paper](https://doi.org/10.3390/rs15061530)
- Assessment of crack severity of asphalt pavements using deep learning algorithms and geospatial system
[Paper](https://doi.org/10.1016/j.conbuildmat.2023.132684)
- Development of AI- and Robotics-Assisted Automated Pavement-Crack-Evaluation System
[Paper](https://doi.org/10.3390/rs15143573)
- Gating attention convolutional networks with dense connection for pixel-level crack detection
[Paper](https://doi.org/10.1007/s00530-022-01008-3)
- Deep learning-based crack segmentation for civil infrastructure: data types, architectures, and benchmarked performance
[Paper](https://doi.org/10.1016/j.autcon.2022.104678)
- Deep Learning based Pavement Crack Detection System
[Paper](https://doi.org/10.1088/1742-6596/2560/1/012045)
- A Novel Detection Method for Pavement Crack with Encoder-Decoder Architecture
[Paper](https://doi.org/10.32604/cmes.2023.027010)
- A Method to Detect Pavement Surface Distress Based on Improved U-Net Semantic Segmentation Network
[Paper](https://ieeexplore.ieee.org/abstract/document/10165980?casa_token=dU6FsMZI_5sAAAAA:am6mgGX8zGX48OO2AYnBQ0h3Rur55RcWsbnr1Ip-gu_Lts0h7iyQ-eFG6t5Pzsh0MMPlhpaR_AI)
- A Deep Supervised Pavement Crack Detection Network with Multiscale Feature Fusion and Feature Learning
[Paper](https://ieeexplore.ieee.org/abstract/document/10327444?casa_token=Qq40oO1YzgYAAAAA:fmtbJ99Co60jY_l7o1JiE-Pqfz_twbjhZ0QJ5XERhY9wtbkNp8VuRSuCBFKhGfydDWMvE0e_q4M)
- CCD Image-Based Pixel-Level Identification Model for Pavement Cracks Under Complex Noises Using Artificial Intelligence
[Paper](https://ieeexplore.ieee.org/abstract/document/10220066)
- Crack Detection Method for Asphalt Pavement Combining Multi-scale Features and Attention Mechanism
[Paper](https://ieeexplore.ieee.org/abstract/document/10512050?casa_token=UFhr5WMqvV8AAAAA:D9i2aXBVRY1g2Mi-IyPmmRaf3obWVlwO4OyTxkQzW1nKjpUZ6ptjthlWopVS1O-V37pwynMsd38)
- PAF-Net: A Progressive and Adaptive Fusion Network for Pavement Crack Segmentation
[Paper](https://ieeexplore.ieee.org/abstract/document/10164180?casa_token=XShsRi37OxMAAAAA:Cqs8EL7ubKpFsWwTiLbLr1hlZdswh5-Fwrm9PWeQMYQgWGgqpTtjEYKj5A-Zys2SlmcUDn4x44Q)

> 2022
- Automatic detection of deteriorated inverted-T patching using 3D laser imaging system based on a true story indiana
[Paper](https://doi.org/10.1093/iti/liac011)
- Pavement Crack Detection on BEV Based on Attention-Unet
[Paper](https://ieeexplore.ieee.org/abstract/document/9998932?casa_token=IbUqc3Va-XIAAAAA:EdnHDDBkJvmoCniYSmrZum_GPZZNYj0EkXTHnnruzEM41syFa3sq-WqOwQRikSIB8YG2h20Bc2w)
- Assessing severity of road cracks using deep learning-based segmentation and detection
[Paper](https://doi.org/10.1007/s11227-022-04560-x)
- Generalized LiDAR Intensity Normalization and Its Positive Impact on Geometric and Learning-Based Lane Marking Detection
[Paper](https://doi.org/10.3390/rs14174393)
- Multi-scale feature fusion network for pixel-level pavement distress detection
[Paper](https://doi.org/10.1016/j.autcon.2022.104436)
- Research on Pavement Crack Detection Algorithm based on Deep Residual Unet Neural Network
[Paper](https://doi.org/10.1088/1742-6596/2278/1/012020)
- CurSeg: A pavement crack detector based on a deep hierarchical feature learning segmentation framework
[Paper](https://doi.org/10.1049/itr2.12173)
- A Method to Improve the Accuracy of Pavement Crack Identification by Combining a Semantic Segmentation and Edge Detection Model
[Paper](https://doi.org/10.3390/app12094714)
- Deep Learning Pavement Crack Detection based on Atrous Convolution and Deep Supervision
[Paper](https://ieeexplore.ieee.org/abstract/document/9723971?casa_token=9OGQvgEkouwAAAAA:cOIFHdeMJaWiZ22DX0BXqUm8BBBJCDsB26hz66-Bbvo-ZHPNT7TDK41u56d__K4w-zB6DZIZr_4)
- A Deeply Supervised Convolutional Neural Network for Pavement Crack Detection With Multiscale Feature Fusion
[Paper](https://ieeexplore.ieee.org/abstract/document/9378802?casa_token=r6i6NPzx1NwAAAAA:1EXuEYfnmJslIwAUqwuiKlDYPf2XYs7lGf9TG8cYJCpZ7WVqQUJGVy04NtvN5_plopySXxrToJE)
- A Crack Detection Algorithm for Concrete Pavement Based on Attention Mechanism and Multi-Features Fusion
[Paper](https://ieeexplore.ieee.org/abstract/document/9525316?casa_token=BklcZQoTFI4AAAAA:xXC5u7XXu6aMQD33DR512gmMwjn8twnpW73Se7p8GOcKi9gNL9rC-SL-ZjF0lxA4nUMxkKFAP_0)

> 2021
- Road pavement crack detection using deep learning with synthetic data
[Paper](https://doi.org/10.1088/1757-899X/1019/1/012036)
- A Lane-Level Road Marking Map Using a Monocular Camera
[Paper](https://ieeexplore.ieee.org/abstract/document/9583170?casa_token=dpXpcN9UKXIAAAAA:hMAMawxeGCyJhkHCv0vyISm99-uTJab6FSu9tu7AAyBNgaB-rP6x2cxPKeClVEi6Kw_A8FMXS5g)
- RiskIPN: Pavement Risk Database for Segmentation with Deep Learning
[Paper](https://doi.org/10.1007/978-3-030-89817-5_5)
- Key Points Estimation and Point Instance Segmentation Approach for Lane Detection
[Paper](https://ieeexplore.ieee.org/abstract/document/9460822)
- Automatic Crack Segmentation in Pavements using a Dilated Encoder-Decoder Network
[Paper](https://ieeexplore.ieee.org/abstract/document/9476956?casa_token=zj02LbgnxR4AAAAA:s4tz4lYcjLUjSy_v1eiQBekNdYNZ7b5vFlEd4-XCZTeVUXLDlDPQTq-A_tsPBlv9SR-yyytsozY)
- Automated pixel-level pavement distress detection based on stereo vision and deep learning
[Paper](https://doi.org/10.1016/j.autcon.2021.103788)
- Pavement Crack Detection Algorithm Based on Densely Connected and Deeply Supervised Network
[Paper](https://ieeexplore.ieee.org/abstract/document/9319182)
- A Novel Convolutional Neural Network For Pavement Crack Segmentation
[Paper](https://ieeexplore.ieee.org/abstract/document/9680172?casa_token=j0WN_sPLy9UAAAAA:Ku9HHwIEJXgZ-kpin2ER1vJg-GqcIp8u-2ObbzVHuAYyA7Rb8JLqT0AY7QrdWecRYWMVJwQH4e0)
- DAUNet: Deep Augmented Neural Network for Pavement Crack Segmentation
[Paper](https://ieeexplore.ieee.org/abstract/document/9531629)
- Hierarchical Semantic Segmentation Based Approach for Road Surface Damages and Markings Detection on Paved Road
[Paper](https://ieeexplore.ieee.org/abstract/document/9640296)
- Pixel-level Road Pavement Defects Segmentation Based on Various Loss Functions
[Paper](https://ieeexplore.ieee.org/abstract/document/9660845?casa_token=PTN2cyjl36oAAAAA:ZfOd3HDSeBheuH2nEoRFJsrltu6-k5fwoqcsQRiPTnVoQST-TcP6vVhSSBBD1ymJVYXmNK6epZs)

> 2020
- CrackU-net: A novel deep convolutional neural network for pixelwise pavement crack detection
[Paper](https://doi.org/10.1002/stc.2551)
- Automatic crack detection on road pavements using encoder-decoder architecture
[Paper](https://doi.org/10.3390/ma13132960)
- Intensity thresholding and deep learning based lane marking extraction and lanewidth estimation from mobile light detection and ranging (LiDAR) point clouds
[Paper](https://doi.org/10.3390/RS12091379)
- Crack Detection of Concrete Pavement With Cross-Entropy Loss Function and Improved VGG16 Network Model
[Paper](https://ieeexplore.ieee.org/abstract/document/9040553)
- Convolutional Neural Network-Based Pavement Crack Segmentation Using Pyramid Attention Network
[Paper](https://ieeexplore.ieee.org/abstract/document/9257500)


### Transformer
> 2025
- RTCNet: A novel real-time triple branch network for pavement crack semantic segmentation
[Paper](https://www.sciencedirect.com/science/article/pii/S1569843224007052)
[Dataset](https://github.com/NJSkate/BeijingHighway-dataset)
- Robust ELM-PID tracing control on autonomous mobile robot via transformer-based pavement crack segmentation
[Paper](https://www.sciencedirect.com/science/article/pii/S0263224124019304?casa_token=llEcEcvI2UgAAAAA:r-4HxSCO4DO9VRUBiRF1lVSr5URhB9r-lpQ7VOEcR2edZaT_URpG3b5R2GWdHM1jVyQCAnPEOJBR)
- Multi-Object Pavement Surface Feature Detection with CNN and Transformer Deep Learning Architecture
[Paper](https://ascelibrary.org/doi/abs/10.1061/9780784486214.032)
- ISTD-CrackNet: Hybrid CNN-transformer models focusing on fine-grained segmentation of multi-scale pavement cracks
[Paper](https://www.sciencedirect.com/science/article/pii/S0263224125005743)
- A transformer-based deep learning method for automatic pixel-level crack detection and feature quantification
[Paper](https://www.emerald.com/ecam/article/32/4/2455/1244805/A-transformer-based-deep-learning-method-for)
- A Hybrid Approach for Pavement Crack Detection Using Mask R-CNN and Vision Transformer Model
[Paper](https://www.sciencedirect.com/org/science/article/pii/S1546221825000086)
- Transformer–CNN Hybrid Framework for Pavement Pothole Segmentation
[Paper](https://www.mdpi.com/1424-8220/25/21/6756)
- Predicting rutting in asphalt pavement of RIOH track using multiple machine learning approaches
[Paper](https://www.tandfonline.com/doi/abs/10.1080/14680629.2025.2517616?casa_token=zFTa9bDkYIoAAAAA:hj1eF1D-Mfp9sDqsE3re9JbJLSCZaFYoA8Q9kUpp5zjvYeGjagFsrP8JG2kOFE6oQf8bl8cNaO4MsWk)
- A real-time multiscale pavement crack-detection model
[Paper](https://link.springer.com/article/10.1007/s11760-025-04836-8)
- BridgeFusionNet: A hybrid convolutional-transformer architecture for road surface crack
[Paper](https://www.sciencedirect.com/science/article/pii/S0952197625020937)
- Dual Framework for Fine Pavement Crack Detection Using Hybrid Attention
[Paper](https://ieeexplore.ieee.org/abstract/document/11085859?casa_token=K3WIZi3TPZ0AAAAA:QzsqyEU1T7UYhRhdnuN_gzw1rhnphunfn96-jer9DKzubvyFgsXFWbYJVH10ySf3Vh1UWFhYQrg)
- A Transformer-Based Pavement Crack Segmentation Model with Local Perception and Auxiliary Convolution Layers
[Paper](https://www.mdpi.com/2079-9292/14/14/2834)
- Autonomous Road Defects Segmentation Using Transformer-Based Deep Learning Models With Custom Dataset
[Paper](https://ieeexplore.ieee.org/abstract/document/11192307)
- Research on pavement crack detection technology based on deep learning
[Paper](https://www.spiedigitallibrary.org/conference-proceedings-of-spie/13792/137920H/Research-on-pavement-crack-detection-technology-based-on-deep-learning/10.1117/12.3090536.full)
- Deep learning approach for detailed block pavement distress segmentation
[Paper](https://www.tandfonline.com/doi/abs/10.1080/10298436.2025.2569616?casa_token=uTDxeSq2lN0AAAAA:05j--22r2Wsh4w6skTpGrnOjU5jXmluAjftwyS48WrRhHJO1kYf3Jc8kH9w8ztI-b4n-kUdO69dgdgk)
- ETAFHrNet: A Transformer-Based Multi-Scale Network for Asymmetric Pavement Crack Segmentation
[Paper](https://www.mdpi.com/2076-3417/15/11/6183)
- Intelligent Detection of Sealed Crack with 2D Asphalt Pavement Images
[Paper](https://ascelibrary.org/doi/abs/10.1061/JPEODX.PVENG-1565?casa_token=TA_FQ6Kx1UEAAAAA:vPzVnesonTwci6swDezZCikss-ghE1sg5Zne4W93NJ4i6GMXIPbveWoe-KO-a_q3_ORW1hN3uR69)
- PPDD: Egocentric Crack Segmentation in the Port Pavement with Deep Learning-Based Methods
[Paper](https://www.mdpi.com/2076-3417/15/10/5446)
- TEM-UNet: A Transformer-Embedded Multiscale Framework for Crack Segmentation
[Paper](https://link.springer.com/chapter/10.1007/978-981-96-7441-1_21)

> 2024
- A Global-Local Fusion Model via Edge Enhancement and Transformer for Pavement Crack Defect Segmentation
[Paper](https://ieeexplore.ieee.org/abstract/document/10759550?casa_token=vBlGpFGW8s4AAAAA:DkTRJ6soYQrE79xd-9A-92bVpObnrrMtrryzSk3GpyDyUbNHFSw9Qc1vIM3OkYB5_YUGVJUEWas)
[Github](https://github.com/MMYZZU/Crack-Segmentation)
- Automated pixel-level pavement marking detection based on a convolutional transformer
[Paper](https://doi.org/10.1016/j.engappai.2024.108416)
- A two-stage framework for pixel-level pavement surface crack detection
[Paper](https://doi.org/10.1016/j.engappai.2024.108312)
- Automated Multi-Type Pavement Distress Segmentation and Quantification Using Transformer Networks for Pavement Condition Index Prediction
[Paper](https://doi.org/10.3390/app14114709)
- Pavement Crack Detection Based on the Improved Swin-Unet Model
[Paper](https://doi.org/10.3390/buildings14051442)
- Bridge crack detection method based on multi-scale feature fusion
[Paper](https://dl.acm.org/doi/abs/10.1145/3677182.3677281)
- Dual-path network combining CNN and transformer for pavement crack segmentation
[Paper](https://doi.org/10.1016/j.autcon.2023.105217)
- SwinCrack: Pavement crack detection using convolutional swin-transformer network
[Paper](https://doi.org/10.1016/j.dsp.2023.104297)
- Detection of Pavement Cracks by Deep Learning Models of Transformer and UNet
[Paper](https://ieeexplore.ieee.org/abstract/document/10606398?casa_token=NURkGegh7vwAAAAA:r4UoecpMOgbIjqQJaPsRKMthr3VvXGqYNeuQnl9IsMeJVcRvWlFyceKVJAlALSrZ9Vyd-G6phk8)
- Research on Pavement Disease Detection Method Based on Improved Mask R-CNN
[Paper](https://ieeexplore.ieee.org/abstract/document/10729350?casa_token=Ia3VqhN1Ng4AAAAA:yZbXcbCxRMZhiqCtSHfugkmw9XJGaJ5kwzpvnQwh7dog3tuLB19C-uAEZWHbBd-EcQJDF1Aaca8)
- LTPLN: Automatic pavement distress detection
[Paper](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0309172)
- The Two-Step Method of Pavement Pothole and Raveling Detection and Segmentation Based on Deep Learning
[Paper](https://ieeexplore.ieee.org/abstract/document/10401010?casa_token=KZG3my6EKTwAAAAA:eTwZWS1WZF5b11JvHg_No-iWDYHNdwlZRjB_XFNH7K3dg0mISMFXa5lYYVUOEGXmzJxeGFsdXcU)
- Pavement Distress Detection Using Street View Images Captured via Action Camera
[Paper](https://ieeexplore.ieee.org/abstract/document/10238350?casa_token=oHed0AMJKQ0AAAAA:PkQ1-B1mvi6gk8hatWikrHXgoaA5dLnkqEHreLH-MCMKC8OZltT6-nNFKxyR0c8HizT9FdELtTI)
- An Universal Framework for Pavement Crack Detection
[Paper](https://ieeexplore.ieee.org/abstract/document/10569668)
- Concrete and Pavement Cracks Detection Leveraging Vision Transformer (ViT) Model
[Paper](https://ieeexplore.ieee.org/abstract/document/10762971?casa_token=5HF88AGbvWEAAAAA:kNRvACQjuD-BoXAVeiAqD4xamt4p711GQzEy9gvuJYtk5Rq-lnrGQJJ6Jl5c-fU9LpPQpd3ROZ4)
- Robust Semantic Segmentation for Automatic Crack Detection Within Pavement Images Using Multi-Mixing of Global Context and Local Image Features
[Paper](https://ieeexplore.ieee.org/abstract/document/10433908?casa_token=SaxhTu66qAoAAAAA:DnGoX4wljm4IfpbJvxTrUyRjXoJVm8jjF3OhTFZ2s4vxFD4UZWLJd3ZlQ41e-Jy9OpX7QmGERo8)
- A Vision-Transformer-Based Convex Variational Network for Bridge Pavement Defect Segmentation
[Paper](https://ieeexplore.ieee.org/abstract/document/10505938?casa_token=TRIOsEDgEpwAAAAA:KvoCQAI_Gqt0HqS4u-ZIPDVNpbyC5pz29-jZlb0zHyfvOATzqp2iM11wRehHk0jrPASrthyiLVY)
- A Transformer-Based Network With Feature Complementary Fusion for Crack Defect Detection
[Paper](https://ieeexplore.ieee.org/abstract/document/10596982?casa_token=AWwfS0l9fesAAAAA:dbDjVPH7lltP5o4QrOqPGmTXeWlLfKqIJLaNNatSj4We6mQ0a4HU3NwOaXE5e7H6ylRHLSRHXoA)
- OptimusLine: Consistent Road Line Detection Through Time
[Paper](https://ieeexplore.ieee.org/abstract/document/10588478?casa_token=4woxVvqanpkAAAAA:3t6PelA1VQbgR75hwJg5U-Gh0BXGm12GkU_744YLxGLje6kFOwiILoI4IQniA7nl5q_Vzn_zf0M)
- Crack Detection, Classification, and Segmentation on Road Pavement Material Using Multi-Scale Feature Aggregation and Transformer-Based Attention Mechanisms
[Paper](https://www.mdpi.com/2673-7108/4/4/36)
- Robust pavement crack segmentation network based on transformer and dual-branch decoder
[Paper](https://www.sciencedirect.com/science/article/pii/S0950061824041680?casa_token=Gyzq1vG7fq0AAAAA:FijiKowiw6yHpycqmVoFKZg_afPBr3SpIEBYZN0K6Wk0Swa-5ASEMWmftmFSmFAGnt3WS__eWQnE)

> 2023
- Detection of Asphalt Pavement Cracks Based on Vision Transformer Improved YOLO V5
[Paper](https://doi.org/10.1061/JPEODX.PVENG-1180)
- Improving Highway Pavement Defect Detection via Swin Transformer Integrated TOOD Model
[Paper](https://ieeexplore.ieee.org/abstract/document/10733894?casa_token=KZWUmgm75nQAAAAA:hPCK68msFKn8b9pXwCXs8b900JRbiG_GgYVLsMjj-nvp5M4MCnsE6bm6S-ag7EWPJ0_oc2-gK1I)
- An Improved YOLOv5 Crack Detection Method Combined with a Bottleneck Transformer
[Paper](https://doi.org/10.3390/math11102377)
- A novel transformer-based network with attention mechanism for automatic pavement crack detection
[Paper](https://doi.org/10.1016/j.conbuildmat.2023.131852)
- Pavement crack detection with hybrid-window attentive vision transformers
[Paper](https://doi.org/10.1016/j.jag.2022.103172)
- Crack45K: Integration of Vision Transformer with Tubularity Flow Field (TuFF) and Sliding-Window Approach for Crack-Segmentation in Pavement Structures
[Paper](https://doi.org/10.3390/buildings13010055)

> 2022
- Pavement crack detection from CCD images with a locally enhanced transformer network
[Paper](https://doi.org/10.1016/j.jag.2022.102825)
- A Fast Inference Vision Transformer for Automatic Pavement Image Classification and Its Visual Interpretation Method
[Paper](https://doi.org/10.3390/rs14081877)
- An Improved YOLOv5 Crack Detection Method Combined With Transformer
[Paper](https://ieeexplore.ieee.org/abstract/document/11010375?casa_token=1IS956pm4TcAAAAA:HdwxQjZFLd0BOPKaGgzr9qVUIfkm9LOElmyNGEt9aJaJU8p_igFMhtJRPQszTPro2R9xwXOTkUM)


### Classical or novel CNN architectures
> 2025
- Multi-layers deep learning model with feature selection for automated detection and classification of highway pavement cracks
[Paper](https://www.emerald.com/sasbe/article-abstract/14/2/511/1240882/Multi-layers-deep-learning-model-with-feature?redirectedFrom=fulltext)
- AI-based pothole detection: a comparative analysis using thermal and photographic imaging
[Paper](https://www.tandfonline.com/doi/abs/10.1080/10298436.2025.2559863?casa_token=RC4PEshOKjkAAAAA:D6IXbE9NQXcvYag_PZzvLtxygSjKt5iP4DAevi-VXIj4bJsil-hBMORuV2evHqPyD-b4nLnl9X_Gnws)
- Enhancing Anomaly Detection in Cycling Paths Using a Hybrid LSTM-VQ-VAE Deep Learning Model
[Paper](https://dl.acm.org/doi/full/10.1145/3719384.3719464)
- Dilated convolution and edge fusion network for crack edge detection
[Paper](https://iopscience.iop.org/article/10.1088/1361-6501/ae06c1/meta?casa_token=L26soEy_a-gAAAAA:n7Mklmk7zG7p6PMudoovxWSUapVGfGZsbaJAGxFEZeNb1-LGS187m8FEZaibFN0EwtHuCnkfjRGWCE1ZSqIqHDcwvJ6kBw)
- Hybrid Deep Learning Framework for Road Surface Classification: Integrating Autoencoder-Based Denoising and CNN-Based Classification
[Paper](https://ieeexplore.ieee.org/abstract/document/10957290)
- Identification of asphalt pavement transverse cracking using vehicle vibration based on multi-sensor fusion and convolutional neural network
[Paper](https://www.tandfonline.com/doi/abs/10.1080/10298436.2025.2548322?casa_token=Xn4QADYOpykAAAAA:LuwLannAlosbmB9-sPVTmZs-MD4G3pbRlu8314oWywA8nZ7-ioht9ycKIm9RimYZiK1tyoRQhTFQJ2c)
- Case Studies of AI and LiDAR Integration for Pothole Detection and Road Condition Monitoring in Seoul, South Korea
[Paper](https://ieeexplore.ieee.org/abstract/document/11169768?casa_token=uBVTf4kFf2UAAAAA:QiOu37Oeft0nmZftPh16gNF7ga3NR-rXVcHpwXqKC8UdNivWZdb7x0j1OfQM6dVaOIdoCCjtHfA)
- A DL-FL Hybrid Model for Auto-Classification of Pavement Damage and Severity Prediction
[Paper](https://ieeexplore.ieee.org/abstract/document/11171917?casa_token=foIMnZJagxUAAAAA:f0V1cxy9jiwejyPDYEh5PN188_fBb-PdPaNj39CVD_0WCkWCq5QV3aLCUBL8Hku7FRI7DoUaIRg)
- A Mask R-CNN Algorithm for Automated Segmentation of Asphalt Road Cracks
[Paper](https://www.sciencedirect.com/science/article/pii/S187705092502602X)
- CDIF-Net: cross-dimensional interactive fusion network with dual-branch attention for pavement crack segmentation
[Paper](https://iopscience.iop.org/article/10.1088/1361-6501/adfb9e/meta?casa_token=TvrhJE2pmi0AAAAA:aAj0MSUMZc-cEOnLmtuELhm_CFKWGh2_5c2FU_B9wrCmP4szVzHB5XbaGFlFzzZ0myqyQqYIAcHib0gsiIlUPEBuDVqbyQ)
- Deep Learning Model Ensemble Applied to Modulus Back-Calculation of Old Cement Concrete Rubblized Overlay Asphalt Pavement
[Paper](https://www.mdpi.com/2076-3417/15/20/11115)
- HiResCrackNet: high-resolution pavement crack segmentation with hierarchical feature adjustment and multi-scale perception
[Paper](https://iopscience.iop.org/article/10.1088/1361-6501/ae09cd/meta?casa_token=naES3oRsb_wAAAAA:DxSwTa2sjxH9qRJz7o9EBTOdy-0Pjm3FWmBUkkR_7bsICoC-sVfAPGnHAQ8bFFUbBA2SObUo376S2eDpoC_dYoqvK5K3Xg)
- Integrating Machine Learning, Remote Sensing, and a Geographic Information System to Determine Road Surface Type and Construction Year from High-Resolution and Multispectral Aerial Imagery: A Case Study in Ames, Iowa
[Paper](https://journals.sagepub.com/doi/full/10.1177/03611981251352515?casa_token=7fQ2ce1dNvMAAAAA%3AYUJpQ9_P3zz7IFBx58IWygD2QcoVDzCYgRr6hIpUuszit_wb-RgL8f8rJnQZZjY3mJZyf4IZgfdzlD0)
- PY-CrackDB: A pavement crack dataset from paraguayan roads for context-aware computer vision models
[Paper](https://www.sciencedirect.com/science/article/pii/S2352340925007826)
- An Integrated Machine Learning-Based Framework for Road Roughness Severity Classification and Predictive Maintenance Planning in Urban Transportation System
[Paper](https://www.mdpi.com/2076-3417/15/24/12916)
- A dual-image fusion instance segmentation model for pavement patch detection
[Paper](https://www.tandfonline.com/doi/full/10.1080/10298436.2025.2472857)
- Pixel-Level Intelligent Recognition of Asphalt Pavement Cracks with an Improved ShuttleNet
[Paper](https://link.springer.com/article/10.1007/s42947-025-00573-w)
- Image-Enhanced Asphalt Crack Detection Research
[Paper](https://www.worldscientific.com/doi/abs/10.1142/S0129156425404218)
- An Improved Deep Learning Framework Based on Multi-Scale Convolutional Architecture for Road Crack Detection
[Paper](https://link.springer.com/chapter/10.1007/978-981-97-8336-6_9)
- Pavement Distress Detection Based on the Staged Deep Learning Classifier Approach
[Paper](https://journals.sagepub.com/doi/full/10.1177/03611981241265689?casa_token=OVLdC9WwQaUAAAAA%3AqLc1iZwxVDDJ6AdnbDgxgf1cD61fVgGxP21Dkb11DiOsJ5siyYJJeg-tXLArN2mcoT1HvmeJzrkekaA)
- Optimizing CNN for pavement distress detection via edge-enhanced multi-scale feature fusion
[Paper](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0319299)
- Evaluating computer vision approaches for counting exposed aggregate number on pavement surface
[Paper](https://www.sciencedirect.com/science/article/pii/S122679882405222X)
- Topology-informed deep learning for pavement crack detection: Preserving consistent crack structure and connectivity
[Paper](https://www.sciencedirect.com/science/article/pii/S0926580525001608?casa_token=Lx9C5bO5ge0AAAAA:b8n82r3Zhb7p_5EBvk9ji6qODEKEDKBcRt6SLs_y54jjslSyMAOxznq3Mf2dtXd80SzWlW6fUUHS)
- Pixel-level pavement crack segmentation using UAV remote sensing images based on the ConvNeXt-UPerNet
[Paper](https://www.sciencedirect.com/science/article/pii/S1110016825003801)
- Pixel-Level Detection of Cracks Based on Loop Semantic Diffusion Integration
[Paper](https://ascelibrary.org/doi/abs/10.1061/JCCEE5.CPENG-6147?casa_token=l7y_lDzKs-4AAAAA:7bW5_WzUug_jsjqYteHN55R_EbJIOsKYugnkVhG55EXQxUTFL8HGBe3ny7iQRGXwfhs9j6N6KbAO&casa_token=sL9zXpNi7EwAAAAA:QsuG4GBudOGkI3gXcg71efUJiUN7LT3ERQJ1yV6weZUVxbbBWKbp6YcCYFWB2ugLDqnCcl2DUndX)
- Deep Metric Learning-Based Classification for Pavement Distress Images
[Paper](https://www.mdpi.com/1424-8220/25/13/4087)
- Adaptive learning network for detecting pavement distresses in complex environments
[Paper](https://www.sciencedirect.com/science/article/pii/S0952197625007845?casa_token=PB7mMaPeRnYAAAAA:xqCefaPoTEldAo4UIuxBI45Ra-z_pkJ1xLutWCUuEZs9l4Jo_PWLkvfJVnky-ktTdVFhLPuWdVOX)
- Context-CrackNet: A context-aware framework for precise segmentation of tiny cracks in pavement images
[Paper](https://www.sciencedirect.com/science/article/pii/S0950061825017337?casa_token=wzHV9iXDzf4AAAAA:rS040aNmrlB45wha3Td8lGwp3vttpBScONAqEo4gOQAYs6p_FMQgXNwQPJZHWynf1Rj4iNZ_BrRy)
- DEPP: Automated detection of pavement patching and nonslip coatings
[Paper](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=4935520)
[Github](https://github.com/sondong88/pavement-patch-and-nonslip-detection.git)
- Pavement pothole detection system based on deep learning and binocular vision
[Paper](https://www.sciencedirect.com/science/article/pii/S2095756425001126)
- Opposition-Based White Shark Optimizer for Optimizing Modified EfficientNetV2 in Road Crack Classification
[Paper](https://ieeexplore.ieee.org/abstract/document/10999102)
- A Two-stage Faster R-CNN Approach for Road Surface Damage Detection
[Paper](https://ieeexplore.ieee.org/abstract/document/11126542)
- Global Context-Aware Framework for Accurate Lane Detection and Appearance Classification
[Paper](https://ieeexplore.ieee.org/abstract/document/10963013?casa_token=rtGcxyiSzDoAAAAA:18pgTWch0noCYp7XcHcIUVMPFNbgptY5Xz9H-k7mV2nC0nXLR6_7vnqYZCIjAJQanpdrnT0ioE4)
- Modeling Multi-Granularity Context Information Flow for Pavement Crack Detection
[Paper](https://ieeexplore.ieee.org/abstract/document/11034652?casa_token=BQOQVkEIrnIAAAAA:EVTUD0dsLtV3pgcwo9MKDLuI4QDrD_eB8jkHHeEW450gqcZ4tvbPVEbJ9IJq_BS-sYFDtc62mHk)
- Boundary-Aware Axial Attention Network for High-Quality Pavement Crack Detection
[Paper](https://ieeexplore.ieee.org/abstract/document/10765917?casa_token=dw08rsu-y_wAAAAA:lQXMwxoyvccqkAiOO7Ntwiqb8Aq4ZixzlgZaQ2QUxQLQ1RNAZ-Uk0aSkxutrEH3pcWfsamctAqI)
- Pavement crack segmentation with deep orthogonal-enhanced generative model
[Paper](https://www.sciencedirect.com/science/article/pii/S1569843225006351)
- Development of AI-Driven Lane Detection and Traffic Sign Recognition with DeepLabV3+ and ResNet101
[Paper](https://ieeexplore.ieee.org/abstract/document/11061584?casa_token=C_SmR-ufBGMAAAAA:rQc-OT7KO5lMzzY2gTPrnSkzEEl-yM98Llq__y-ROLDd_gWlBbPK3If5ikFVXcaizSI8rStFEpA)
- A Fused Multiscale Pictorial Sequence Learning Mechanism Applied to Pavement Detection
[Paper](https://ieeexplore.ieee.org/abstract/document/10824775)

> 2024
- A Bio-Inspired Network With Automatic Brightness Adaptation for Pavement Crack Detection in Different Environments
[Paper](https://ieeexplore.ieee.org/abstract/document/10704761?casa_token=mZ-NUmDp6h0AAAAA:pWJDBgYUnJpdEGR8sbHlktnYJtOupzHVh_Wh8An2eEpwHMPUe6gc_kkV_Wk03lLJyW4FsuCduj8)
[Github](https://github.com/zwuser1227/PCDNet)
- Pixel-level detection of multiple pavement distresses and surface design features with ShuttleNetV2
[Paper](https://doi.org/10.1177/14759217231183656)
- A method of hybrid dilated and global convolution networks for pavement crack detection
[Paper](https://link.springer.com/article/10.1007/s00530-024-01408-7)
- Research on pothole road recognition based on CAMB attention mechanism and Mish function improved convolutional neural network MobileNetV3
[Paper](https://doi.org/10.1145/3673277.3673359)
- Advancement in Pavement Condition Assessment: an AI-Based Computer Vision Approach
[Paper](https://ieeexplore.ieee.org/abstract/document/10776158?casa_token=7SatGO_lhusAAAAA:-YE7uF8lgZZgs77zYQsyzR1PxQtO6gJuKwciDSfv2axMGOLGyN_VpP7pChH2IstF4MYWK1ekkC0)
- CNN-based network with multi-scale context feature and attention mechanism for automatic pavement crack segmentation
[Paper](https://www.sciencedirect.com/science/article/pii/S0926580524002188?casa_token=WievfcMJtCgAAAAA:Abpu45vucm0ShW7JZqnS-erbcDrH8yRgED6RFQve7ioEzOw3xiNPNjNBWBh1F2mLYXHMNEf0vNTu)
- An Automated Instance Segmentation Method for Crack Detection Integrated with CrackMover Data Augmentation
[Paper](https://doi.org/10.3390/s24020446)
- Spliced Multimodal Residual18 Neural Network: A Breakthrough in Pavement Crack Recognition and Categorization
[Paper](https://ieeexplore.ieee.org/abstract/document/10606499)
- Scalable and Efficient SSD-Based Lane Detection Model for Autonomous Vehicle Systems
[Paper](https://ieeexplore.ieee.org/abstract/document/10892750?casa_token=vkRd0zDw8aMAAAAA:yu8g3vTGvmZEEiKYsfOla1im6xDQJLUjc13MKAYvz8FCCJl0YGJ4-kNtAVXMfm1Z2UMgRBx6iHc)
- CBAM-Optimized Automatic Segmentation and Reconstruction System for Monocular Images With Asphalt Pavement Potholes
[Paper](https://ieeexplore.ieee.org/abstract/document/10414375?casa_token=xYe7DFFKYmQAAAAA:5KgyDeFUvuXHOozozIXJF03T3ffjvIFkUbmtjLXYNwsKbyyhoaGRHj7f6YYpObV6JoWwF2H_40Q)
- Bottom-Up Cracks Detection in Road Pavement in Artificial Neural Network
[Paper](https://ieeexplore.ieee.org/abstract/document/10796029?casa_token=O3efSoW-8ysAAAAA:ZQ1lY-lxCwx7mIZABs-VSeVIflHpC_sCkgOijGk6qc_5D7nORz2unwherqwYel0exEk7_QwuSu4)
- Automatic Detection of Asphalt Pavement Crack Width Based on Machine Vision
[Paper](https://ieeexplore.ieee.org/abstract/document/10768199?casa_token=JWLgUodVpj4AAAAA:aJtyW_7oGnAWxF-t3kblrHYSNZ5YZ0TDfCHc4Hn9xH7M5zFGB-LzGRyN2y5Dw0LCBJNasAk5TyQ)
- Efficient Lane Detection Method for Challenging Road Environments
[Paper](https://ieeexplore.ieee.org/abstract/document/10531623)
- Detection and Classification of Types of Cracks Using Deep Learning
[Paper](https://ieeexplore.ieee.org/abstract/document/10624942?casa_token=LHSI64MxofQAAAAA:4mw1F_M2kP-JW-N4F339PjsB4ow0-nVkbCPA4XqAnsalVjNXSlWF_3U9kQBMCgIut412QKId464)
- Research on Image Segmentation Methods of Highway Pavement Distress Based on Semantic Segmentation Convolutional Neural Network
[Paper](https://ieeexplore.ieee.org/abstract/document/10671560?casa_token=q_j_KP0HP5EAAAAA:kvE016b6JryrvzZEZLmOW6IB1HVz2hlgfna128Ms2oa_JGMKCwsbyEUHIfuX_0QjGXp0v6Rq4vI)
- Automated Pavement Distress Detection Based on Convolutional Neural Network
[Paper](https://ieeexplore.ieee.org/abstract/document/10613388)
- Classification Methoed of Cement Concrete Pavement Conditions Based on Improved EfficientNet
[Paper](https://ieeexplore.ieee.org/abstract/document/10859908?casa_token=GKJ-ffby8aEAAAAA:9ScHUKxmoCjRoDoMxgurJtwL2LJ9a0GpArip35mNZLCoxfpH3lQuXz-oy4Y8NHLpQIpLrWsFpWk)
- A Novel Applicable Shadow Resistant Neural Network Model for High-Efficiency Grid-Level Pavement Crack Detection
[Paper](https://ieeexplore.ieee.org/abstract/document/10494809?casa_token=ee0emyL0GlIAAAAA:cExsslSVccIkiqiSN_OUrfd5Nr4nMbCj0AWXPEWKQNjs8_S_DGszkF_1610jxpiy3-xR76u0FJk)
- Research on Automatic Identification of Asphalt Payment Defects Based on Deep Learning
[Paper](https://ieeexplore.ieee.org/abstract/document/10548739)

> 2023
- Learning Light Fields for Improved Lane Detection
[Paper](https://ieeexplore.ieee.org/abstract/document/9999224)
- Gradient and self-attention enabled convolutional neural network for crack detection in smart cities
[Paper](https://ieeexplore.ieee.org/abstract/document/10476066?casa_token=CLJCuqLvPRsAAAAA:0lCRhT042ehqaEA_6cd_rNNkzXP9Hw3Wg9vFMMbmQz-p-9NMDcPUMqU8lDxt75xjRopqtWP-yo4)
- Smart Road Damage Survey System Using Machine Vision and IoT Technology
[Paper](https://ieeexplore.ieee.org/abstract/document/10428992?casa_token=rNl3-N6_GAsAAAAA:DgfJpCUSH_fFcBAShrJCFVG3E_gdejFvCFyuTYwj6qeEM80TyNdll20w-hkg0e9C33kqVmT1KFc)
- CrackNet: A Backbone Network for Pavement Crack Analysis
[Paper](https://ieeexplore.ieee.org/abstract/document/10428479?casa_token=OLSFNDfpeQ8AAAAA:O-OKZs4QTpDqKfsu3FeTjfhQ2hPMga03dRU6y8d6t0zBnwtcuDl5PkD_ZFj8wJPdJE9asgMG9X8)
- Enhanced Road Lane Marking Detection System: A CNN-Based Approach for Safe Driving
[Paper](https://ieeexplore.ieee.org/abstract/document/10464405)
- Analysis of Different Deep Learning Algorithms for Road Surface Damage Detection
[Paper](https://ieeexplore.ieee.org/abstract/document/10150453?casa_token=iXL4i_dNA-8AAAAA:DqFJish13PkZfsVa1h-a1Yum8lRXoHxyrC5muxGHibJOBAjFKsUuucx7DqBuhiVAwF5o09jr6WU)
- DRMNet: A Multi-Task Detection Model Based on Image Processing for Autonomous Driving Scenarios
[Paper](https://ieeexplore.ieee.org/abstract/document/10187716?casa_token=2JWplK2kUVQAAAAA:2cAEUzWiaqvQH6DcL7b2eh8SYODc1no9oTqdVhqy1M9BUC59G97kQP2TU807_7MiDCBiA7kQdd8)
- Novel Road Crack Detection Technology Based on Deep Learning
[Paper](https://ieeexplore.ieee.org/abstract/document/10332661?casa_token=0YPy3ZZADwAAAAAA:B6LiLc3cIMavBzNkbiz6GfLbiG7mU-r-AyvlxiCVS3yy1K4fhVomEloqFHR7B1HuF4wCq6j833k)
- Synergizing Low Rank Representation and Deep Learning for Automatic Pavement Crack Detection
[Paper](https://ieeexplore.ieee.org/abstract/document/10132879?casa_token=SHX1iUoYjdkAAAAA:8PzUf5v8vIkTgvHCLBIzOddwtDh2KivONsRmwWSjirObcDVwimKhCSMWoGtDT1Xff6KDfWGA69g)
- Intelligent identification of pavement cracks based on PSA-Net
[Paper](https://doi.org/10.3389/fenvs.2023.1105467)
- Automated Pixel-Level Detection of Expansion Joints on Asphalt Pavement Using a Deep-Learning-Based Approach
[Paper](https://doi.org/10.1155/2023/7552337)
- Automated Pavement Crack Detection Using Deep Feature Selection and Whale Optimization Algorithm
[Paper](https://doi.org/10.32604/cmc.2023.042183)
- Lane line detection and departure estimation in a complex environment by using an asymmetric kernel convolution algorithm
[Paper](https://doi.org/10.1007/s00371-021-02353-6)
- A Low-Cost Deep Learning System to Characterize Asphalt Surface Deterioration
[Paper](https://doi.org/10.3390/rs15061701)
- Comparison of deep convolutional neural network classifiers and the effect of scale encoding for automated pavement assessment
[Paper](https://doi.org/10.1016/j.jtte.2022.08.002)
- Comparing Different Deep Learning Architectures as Vision-Based Multi-Label Classifiers for Identification of Multiple Distresses on Asphalt Pavement
[Paper](https://doi.org/10.1177/03611981221127273)
- A hybrid deep learning pavement crack semantic segmentation
[Paper](https://doi.org/10.1016/j.engappai.2023.106142)
- Multi-scale triple-attention network for pixelwise crack segmentation
[Paper](https://doi.org/10.1016/j.autcon.2023.104853)
- Automated Segmentation and Deterioration Determination of Road Markings
[Paper](https://doi.org/10.1061/JPEODX.PVENG-1181)
- Crack segmentation in the wild using convolutional neural networks and bootstrapping
[Paper](https://doi.org/10.1002/eer2.52)
- Automatic identification of pavement cracks in public roads using an optimized deep convolutional neural network model
[Paper](https://doi.org/10.1098/rsta.2022.0169)
- Intelligent pixel-level pavement marking detection using 2D laser pavement images
[Paper](https://doi.org/10.1016/j.measurement.2023.113269)
- Advanced crack detection and quantification strategy based on CLAHE enhanced DeepLabv3+
[Paper](https://doi.org/10.1016/j.engappai.2023.106880)
- A Novel Road Crack Detection Technology Based on Deep Dictionary Learning and Encoding Networks
[Paper](https://doi.org/10.3390/app132212299)
- Policy Gradient-Based Focal Loss to Reduce False Negative Errors of Convolutional Neural Networks for Pavement Crack Segmentation
[Paper](https://doi.org/10.1061/JITSE4.ISENG-2157)

> 2022
- An Iteratively Optimized Patch Label Inference Network for Automatic Pavement Distress Detection
[Paper](https://ieeexplore.ieee.org/abstract/document/9447759)
[Github](https://github.com/DearCaat/ioplin)
[Dataset](https://dearcaat.github.io/CQU-BPDD/)
- Crack Detection and Comparison Study Based on Faster R-CNN and Mask R-CNN
[Paper](https://doi.org/10.3390/s22031215)
- Beyond Crack: Fine-Grained Pavement Defect Segmentation Using Three-Stream Neural Networks
[Paper](https://ieeexplore.ieee.org/abstract/document/9660770?casa_token=58P9zQSdKWcAAAAA:QmKSwjBSuMOUtrO3bKUYYU3FJBm-iHPTEFeQLKkBrZRF8M--KhlElxCQyAmErdjMnKmyfnuhMts)
- Deep learning and infrared thermography for asphalt pavement crack severity classification
[Paper](https://doi.org/10.1016/j.autcon.2022.104383)
- Deep Metric Learning-Based for Multi-Target Few-Shot Pavement Distress Classification
[Paper](https://ieeexplore.ieee.org/abstract/document/9459530?casa_token=ad6-6X-zSaoAAAAA:SJVx1FRXRB2cxx6txgHJsPcS74oxNhmVx7ePObAsG-7-EeZdifNlZY564KjrmytPIinBj2BphDU)
- Robust Crack Detection Method by Reconstruction-Based Segmentation Network in Road Maintenance
[Paper](https://ieeexplore.ieee.org/abstract/document/10065620?casa_token=6l55iZzm4TIAAAAA:PdqK5uNVuOxFBW80qFFakHO1eFX2G1f2CSgZXWuw5Rd1mxtIZzKeE8FS78cImMjqykzD2wYMYcI)
- Fast Crack Segmentation with Depth-to-Space Operator for Pavement Maintenance
[Paper](https://ieeexplore.ieee.org/abstract/document/9885168?casa_token=NTSkFuKyYlAAAAAA:Oi66OuWYOUYlAZMYIix863KsQ4-G2s2ePjNB4RhGarrjt4QT5Uf-HUlzjcdjIW1aGwd4_hXqLNw)
- A Novel Deep Learning Method for the Identification and Categorization of Footpath Defects based on Thermography
[Paper](https://ieeexplore.ieee.org/abstract/document/9951904?casa_token=BBnocN0gbyIAAAAA:EXN6RXAYMPdEbld7Br9xd_x01PWQ5rmGJN39s2Yd9vUd1jI4DXoV4VyNbN-3t3tBj61l1aSqq20)
- Analysis of Deep Learning Methods for Fracture Segmentation of Road surface under on Encoder and Decoder
[Paper](https://ieeexplore.ieee.org/abstract/document/9914306?casa_token=P44FKRRbscUAAAAA:1TLOGTmW1O5F1pBbN0soE1U5FnEG8gAWSl1Rj2nSM2MTLGoEqaYBgHRa9kXLbYjmkDbtNCpcgIg)
- DMA-Net: DeepLab With Multi-Scale Attention for Pavement Crack Segmentation
[Paper](https://ieeexplore.ieee.org/abstract/document/9741463?casa_token=LMTsws-6Wp0AAAAA:87CajOIuYbFSRvhRpMcN6zec2o6ISqgpXtZQKLbLYjjqX9fe_JLngu727Pncy-THNqdi9v2j0iA)
- Deep-Learning-Based Intelligent PotholeEye+ Detection Pavement Distress Detection System
[Paper](https://ieeexplore.ieee.org/abstract/document/9792696?casa_token=uUIs4moI_W0AAAAA:9wdrfyQgoD_zk8s9dvo6T634cFOwH0zHNmfswNWe-FREXpxyWgmREv0GmZvCBLd8nLez4E5Z6Ow)
- A Deep Learning Method for Pavement Crack Identification Based on Limited Field Images
[Paper](https://ieeexplore.ieee.org/abstract/document/9745469?casa_token=G9lQrgB0Z-kAAAAA:OBGGr8Rqqqw6kxhWJnesi9yRJvYwM0FRs5Xh6iJLCD5MiUNFSzou9SH6KTCJIkTV3dxMoX47Qnc)
- You Need Dilated Convolution for Pavement Crack Detection
[Paper](https://ieeexplore.ieee.org/abstract/document/10054860?casa_token=b8nx8OaaMBMAAAAA:Tu8fgP26AWUIONAw291Sh9zrX2sbv5P2K_V_uMAUuKTX6gOSJaNwj3fNa-R1ZdEt0Ku-lv5ozLc)
- A two-stream crack detection model based on SegNet
[Paper](https://ieeexplore.ieee.org/abstract/document/10036770?casa_token=tuzZU0zceCEAAAAA:jEZ0tMpHdco7cE3POFFuHvCpSQHWY3tT2AUyW52YD0NV2k-8cFyELLxRUdDlDUOjib0XlEo0qnI)
- A Method of Hierarchical Feature Fusion and Connected Attention Architecture for Pavement Crack Detection
[Paper](https://ieeexplore.ieee.org/abstract/document/9712196?casa_token=3tgFgxWYEgkAAAAA:_bgPX_8MWdig0N2FfcA6Cr3388wHBR1g_wvEhBj9PH4tohxy1vVvKXnwWQ7fqUDLdr-zPlXvXo8)
- ConTrack Distress Dataset: A Continuous Observation for Pavement Deterioration Spatio-Temporal Analysis
[Paper](https://ieeexplore.ieee.org/abstract/document/9899382?casa_token=pOCV8eoJeRgAAAAA:qgF5ahSz7Jt338M_Hh7oWm27ebHB7Ury90DNfkfRPH7K0NqO_MoE4dt7wi0aiYxiTjHHp7ClBvg)
- LPCNet: Lane detection by lane points correction network in challenging environments based on deep learning
[Paper](https://ieeexplore.ieee.org/abstract/document/9960098?casa_token=L_j0yPw5WqAAAAAA:iJGYVZ5u2AQiqDim1ZTnWw1Fyj6pppnF5a-WycG3Qxl6OJd-_P3Q3RmSl_OKpUTls0HOroOkRrs)
- A Deep Learning based Process Model for Crack Detection in Pavement Structures
[Paper](https://ieeexplore.ieee.org/abstract/document/9763286)
- Linear Split Attention for Pavement Crack Detection
[Paper](https://doi.org/10.1007/978-981-19-7943-9_6)
- Efficient approach to automated pavement manhole cover detection with modified faster R-CNN
[Paper](https://doi.org/10.1093/iti/liac006)
- Automated asphalt pavement damage rate detection based on optimized GA-CNN
[Paper](https://doi.org/10.1016/j.autcon.2022.104180)
- Detection of Highway Pavement Damage Based on a CNN Using Grayscale and HOG Features
[Paper](https://doi.org/10.3390/s22072455)
- Automatic Pavement Defect Detection and Classification Using RGB-Thermal Images Based on Hierarchical Residual Attention Network
[Paper](https://doi.org/10.3390/s22155781)
- Automatic Detection and Assessment of Pavement Marking Defects with Street View Imagery at the City Scale
[Paper](https://doi.org/10.3390/rs14164037)
- Automatic damage segmentation in pavement videos by fusing similar feature extraction siamese network (SFE-SNet) and pavement damage segmentation capsule network (PDS-CapsNet)
[Paper](https://doi.org/10.1016/j.autcon.2022.104537)
- Asphalt pavement fatigue crack severity classification by infrared thermography and deep learning
[Paper](https://doi.org/10.1016/j.autcon.2022.104575)
- Deep Learning Based Infrared Thermal Image Analysis of Complex Pavement Defect Conditions Considering Seasonal Effect
[Paper](https://doi.org/10.3390/s22239365)

> 2021
- Multi-stage Deep Learning Technique with a Cascaded Classifier for Turn Lanes Recognition
[Paper](https://ieeexplore.ieee.org/abstract/document/9659973)
- Attention Based Coupled Framework for Road and Pothole Segmentation
[Paper](https://ieeexplore.ieee.org/abstract/document/9412368?casa_token=FzNZ3JO_lp8AAAAA:VS1p2tisWyqV5pprWMXk8JgWXCE6E5NSwYQh8Fs1-gsBX8374ipNLOElZz0oeLEbv16unooes3w)
- TB-Net: A Three-Stream Boundary-Aware Network for Fine-Grained Pavement Disease Segmentation
[Paper](https://openaccess.thecvf.com/content/WACV2021/html/Zhang_TB-Net_A_Three-Stream_Boundary-Aware_Network_for_Fine-Grained_Pavement_Disease_Segmentation_WACV_2021_paper.html)
- Road Surface Segmentation - Pixel-Perfect Distress and Object Detection for Road Assessment
[Paper](https://ieeexplore.ieee.org/abstract/document/9551591?casa_token=jazJEufsgpEAAAAA:z5DYmfh8cAE9dfvZTU8kx-M_9RGW0qJ_3yJ8KXlLKryb0KRvAcSNrVaL3HYkwQ-42l2DEg2LLzU)
- Automatic Inspection and Evaluation System for Pavement Distress
[Paper](https://ieeexplore.ieee.org/abstract/document/9548777?casa_token=5sglSfsT62gAAAAA:74z9ESqKygAl82Ye-xPfqGSoLU66hUwLp275mOA1rTocWzDd-TpJpO5f7S3pjM70tuoTN8jJsE8)
- Autonomous Road Pavement Inspection and Defect Analysis for Smart City Maintenance
[Paper](https://ieeexplore.ieee.org/abstract/document/9483534?casa_token=wm8B8Oy0DlwAAAAA:shBO3AqYc3Pin-SLb2D2rTiGJjKPyX4xhziF3VqDH16E4ddjgErKgEqmPUO0TwNBeEZN-Iuwr-w)
- Pavement Crack Detection Using Multi-stage Structural Feature Extraction Model
[Paper](https://ieeexplore.ieee.org/abstract/document/9506369?casa_token=XLWQIusl5dIAAAAA:hN5bbGtEUXxaN4LV-lplmGN1u7GvF0uhJ4cNlgnj6s0HIS_3kpjSNo1qSVzMMCqgJym_BGhvpPc)
- Pixel-Level Intelligent Segmentation and Measurement Method for Pavement Multiple Damages Based on Mobile Deep Learning
[Paper](https://ieeexplore.ieee.org/abstract/document/9580900)
- Pavement Crack Identification Based on Deep Learning and Denoising Model
[Paper](https://ieeexplore.ieee.org/abstract/document/9654601?casa_token=Xj3M85xBPP0AAAAA:EpY3e512z1KHQgU4px8Fd9baJZyu1zj6VLT8tnPOJyXI2LWnT-Jq8xbPxEdn1xTMiFb5h28R7PY)
- Automatic recognition and analysis system of asphalt pavement cracks using interleaved low-rank group convolution hybrid deep network and SegNet fusing dense condition random field
[Paper](https://doi.org/10.1016/j.measurement.2020.108693)
- Potholeeye+: Deep-learning based pavement distress detection system toward smart maintenance
[Paper](https://doi.org/10.32604/cmes.2021.014669)
- Pavement image data set for deep learning: A synthetic approach
[Paper](https://doi.org/10.1061/9780784483503.025)
- Concrete Crack Detection Algorithm Based on Deep Residual Neural Networks
[Paper](https://doi.org/10.1155/2021/3137083)
- Crack grid detection and calculation based on convolutional neural network
[Paper](https://doi.org/10.1139/cjce-2020-0246)
- Automatic detection of cracks in asphalt pavement using deep learning to overcome weaknesses in images and gis visualization
[Paper](https://doi.org/10.3390/app11030892)
- Crack detector automation for roads by deep learning
[Paper](https://doi.org/10.1109/INDIACom51348.2021.00130)
- Deep learning-based visual crack detection using Google Street View images
[Paper](https://doi.org/10.1007/s00521-021-06098-0)
- Pixel-level pavement crack segmentation with encoder-decoder network
[Paper](https://doi.org/10.1016/j.measurement.2021.109914)
- Multi-scale spatial convolution algorithm for lane line detection and lane offset estimation in complex road conditions
[Paper](https://doi.org/10.1016/j.image.2021.116413)
- RoadID: A Dedicated Deep Convolutional Neural Network for Multipavement Distress Detection
[Paper](https://doi.org/10.1061/JPEODX.0000317)
- Automatic Classification and Quantification of Basic Distresses on Urban Flexible Pavement through Convolutional Neural Networks
[Paper](https://doi.org/10.1061/JPEODX.0000321)

> 2020
- Road Surface Marking Recognition and Road Surface Quality Evaluation Using Convolution Neural Network
[Paper](https://ieeexplore.ieee.org/abstract/document/9271368)
- FasterRCNN Monitoring of Road Damages: Competition and Deployment
[Paper](https://ieeexplore.ieee.org/abstract/document/9377871?casa_token=XF9AavBMSM4AAAAA:YVO-bPTm-i3lDW8QNKui0a9-JbXFMg3idSLdPPEPhbLfQT-P307TR9KP228QefZ0e-5inTKXYdY)
- Detecting Various Road Damage Types in Global Countries Utilizing Faster R-CNN
[Paper](https://ieeexplore.ieee.org/abstract/document/9378245?casa_token=HQXpet_wuvcAAAAA:alRv5iXkMemDMvkQBMcLXQM5QFVEkPMy71QdkhW2F7pXhCttAjdHHNwY7N7ok4PWIJv2v_DR3h0)
- A Two-Stream Context-Aware ConvNet for Pavement Distress Detection
[Paper](https://ieeexplore.ieee.org/abstract/document/9163538?casa_token=1PGBrEtuEekAAAAA:XPpnYNArSYSxjiyoHAnCEBUTj9n_DyOfHVfdTFbgckhNvIyccNOfijtZOGjC0ORtgU-3iY1ZSAg)
- Pixel-Level Cracking Detection on 3D Asphalt Pavement Images Through Deep-Learning- Based CrackNet-V
[Paper](https://ieeexplore.ieee.org/abstract/document/8620557?casa_token=C4DTWaThZ3UAAAAA:67Ek3R3fT6aJMNlVTiauQxnlPAN6ilU9TYSzK723Fz-Oh_txNbH3dDpozcJ9Q1Bgb2V409O3ZeE)
- Towards low-cost pavement condition health monitoring and analysis using deep learning
[Paper](https://doi.org/10.3390/app10010319)
- Internet of things with bio-inspired co-evolutionary deep-convolution neural-network approach for detecting road cracks in smart transportation
[Paper](https://link.springer.com/article/10.1007/s00521-020-05401-9)
- Pavement Crack Detection and Segmentation Method Based on Improved Deep Learning Fusion Model
[Paper](https://doi.org/10.1155/2020/8515213)
- Densely connected deep neural network considering connectivity of pixels for automatic crack detection
[Paper](https://doi.org/10.1016/j.autcon.2019.103018)
- Ensemble of deep convolutional neural networks for automatic pavement crack detection and measurement
[Paper](https://www.mdpi.com/2079-6412/10/2/152)
- Road Crack Detection Using Deep Neural Network with Receptive Field Block
[Paper](https://doi.org/10.1088/1757-899X/782/4/042033)
- Deep learning-based roadway crack classification using laser-scanned range images: A comparative study on hyperparameter selection
[Paper](https://www.sciencedirect.com/science/article/pii/S0926580519312798?casa_token=PVqvSwGLwLgAAAAA:q_fiVHsXmhv-JSp37Fj_BbmuS5LiGj8mI92BPP5Tvjzou0wUMUIG41uXc2sWXrSRkW1Yyn_BGhJm)
- ARF-Crack: rotation invariant deep fully convolutional network for pixel-level crack detection
[Paper](https://doi.org/10.1007/s00138-020-01098-x)
- Pavement defect detection with fully convolutional network and an uncertainty framework
[Paper](https://doi.org/10.1111/mice.12533)

### GAN
> 2025
- An Innovative Pavement Performance Prediction Method Based on Few-Shot Learning
[Paper](https://ascelibrary.org/doi/abs/10.1061/JPEODX.PVENG-1583?casa_token=a3VzmOXJPxsAAAAA:R_PO0m1oKMDChQzAsYCd98uTQ0D1s_q4oEql4solbM1dHUeKBk2M1KMNUVvB6b03ZGEaj2mc936J)
- Research on the automatic crack detection system of asphalt pavement based on deep learning
[Paper](https://dl.acm.org/doi/full/10.1145/3701100.3701125)
- Conditional Pavement Crack Data Generation for Selective Data Augmentation Using GANs
[Paper](https://ieeexplore.ieee.org/abstract/document/11144507?casa_token=w5Mx4Cg7ZDgAAAAA:9mL6jxODPMAl8eArcDQn3gOla-MvhgAotUqGdScBmS0fmzOsJ2nFCUJcDfC4t0M4VWtO0wjvXo8)
- Data generation for asphalt pavement evaluation: Deep learning-based insights from generative models
[Paper](https://www.sciencedirect.com/science/article/pii/S2214509525009143)
- High quality training set development for road crack detection using progressive data-driven models with integrated identification
[Paper](https://www.sciencedirect.com/science/article/pii/S2214509525012148)
- Enhancing structural health monitoring: Conditional GAN-based crack detection in concrete and asphalt surfaces
[Paper](https://journals.sagepub.com/doi/full/10.1177/13694332251381215?casa_token=iGxe894Bi1gAAAAA%3ALV4cUdmN2LvrR7c1YufSsE5bZBgLWUjyMMZ2-3oKcjo_U3NFU7ShFda8KdCCN6-7R-53Eo-9pEX634Q)
- Generative adversarial network for real-time identification and pixel-level annotation of highway pavement distresses
[Paper](https://www.sciencedirect.com/science/article/pii/S0926580525001621?casa_token=ldgqOxCb_pUAAAAA:ZrNZwlVGZoZ3dNf_hTa_l6X589MOYI6NKawJ-opdsmTh5gg6Mks-xi8PNkTQxKHCZ8WpXmsEf7JH)
- A Shadow-Robust Pavement Damage Detection Framework Based on RACycle-GAN and DDE-YOLOv8
[Paper](https://ieeexplore.ieee.org/abstract/document/10965794?casa_token=MYgrJESZupsAAAAA:HR1RkZWVqv5WRniDDroxXykfNdFUlhuD9iF8xU7rzltWVu7xcp575Xb1q1ZBDqY51IFbn7Oegk4)
> 2024
- A three-stage pavement image crack detection framework with positive sample augmentation
[Paper](https://doi.org/10.1016/j.engappai.2023.107624)
- Bridging Data Distribution Gaps: Test-Time Adaptation for Enhancing Cross-Scenario Pavement Distress Detection
[Paper](https://openurl.ebsco.com/EPDB%3Agcd%3A16%3A24966864/detailv2?sid=ebsco%3Aplink%3Ascholar&id=ebsco%3Agcd%3A181961449&crl=c&link_origin=scholar.google.com)
- Leveraging a deep learning generative model to enhance recognition of minor asphalt defects
[Paper](https://www.nature.com/articles/s41598-024-80199-3)
- Classification of pothole pavement based on pseudo-sample generation augmentation
[Paper](https://ieeexplore.ieee.org/abstract/document/10845491)
- CrackCLF: Automatic Pavement Crack Detection Based on Closed-Loop Feedback
[Paper](https://ieeexplore.ieee.org/abstract/document/10328544?casa_token=n7GixT7X1BoAAAAA:P1Ocl6NNnJNgJVqMZQkWZvf3zoFo1v0o5mTqsBmQUORuy5HT-Exc2xm4GW06VXWQ6UdbtHjMZ7o)
- A pavement crack synthesis method based on conditional generative adversarial networks
[Paper](https://doi.org/10.3934/mbe.2024038)
- Research on pavement crack detection algorithm based on Adversarial and Depth-guided Network
[Paper](https://doi.org/10.1117/12.3021078)
> 2023
- Integrated APC-GAN and AttuNet Framework for Automated Pavement Crack Pixel-Level Segmentation: A New Solution to Small Training Datasets
[Paper](https://ieeexplore.ieee.org/abstract/document/10021216?casa_token=qWIzY4gMcE8AAAAA:q7EwdRDcaGbUGdMdyapkShvj02khaorwPpFKMjSQ9niZzbDvBD40-ii7g4n-iBiHOt6M983msMY)
- Pavement Image Enhancement in Pixel-Wise Based on Multi-Level Semantic Information
[Paper](https://ieeexplore.ieee.org/abstract/document/10220435?casa_token=7MHMRoPhyggAAAAA:ZiMss2ecBKtGpXajA-uZPu-qxpOG0W9eOV1NhfbULkzGW90csGI-62bsSsPpLLUFia78NbjAZ30)
- A deeper generative adversarial network for grooved cement concrete pavement crack detection
[Paper](https://doi.org/10.1016/j.engappai.2022.105808)
- Enhancing Pavement Distress Detection Using a Morphological Constraints-Based Data Augmentation Method
[Paper](https://doi.org/10.3390/coatings13040764)
> 2022
- Data Augmentation by an Additional Self-Supervised CycleGAN-Based for Shadowed Pavement Detection
[Paper](https://www.mdpi.com/2071-1050/14/21/14304)
- Pavement crack detection algorithm based on generative adversarial network and convolutional neural network under small samples
[Paper](https://doi.org/10.1016/j.measurement.2022.111219)
- Lane Detection based on Object Detection and Image-to-image Translation
[Paper](https://ieeexplore.ieee.org/abstract/document/9412400?casa_token=a8V-rE0EU-oAAAAA:-3hO5v7wv5aJY3Jaj2z1lIJwQip6bs71YAlTdkcz4TlbtbNikyVCQrqWTV9_4cDIpHIQktP8OH4)
- LanePainter: Lane Marks Enhancement via Generative Adversarial Network
[Paper](https://ieeexplore.ieee.org/abstract/document/9956446?casa_token=C2uVH-eOMJYAAAAA:awf9PYoawEhPMcDmkDWdvMk1rsMD1GKE6IzL-4jPihT0OhQwWj8GWPZXn1pBAXDg-K8lFz_38LM)
- Automatic Detection and Counting System for Pavement Cracks Based on PCGAN and YOLO-MF
[Paper](https://ieeexplore.ieee.org/abstract/document/9745793?casa_token=gcfiplorQGAAAAAA:RYLY2v43kATuKGafbWFhn18Bg5I5BaXupivc2YG6JJu6Xh28QtHZQ9j2zjg_Sg5CUO-kbjAiCIw)
- Super-Resolution Reconstruction Method of Pavement Crack Images Based on an Improved Generative Adversarial Network
[Paper](https://doi.org/10.3390/s22239092)
> 2021
- Virtual generation of pavement crack images based on improved deep convolutional generative adversarial network
[Paper](https://doi.org/10.1016/j.engappai.2021.104376)
> 2020
- CrackGAN: Pavement Crack Detection Using Partially Accurate Ground Truths Based on Generative Adversarial Learning
[Paper](https://ieeexplore.ieee.org/abstract/document/9089245?casa_token=8IAQWpEf6cwAAAAA:nDhA3FD09s-tjaIS8axC5A6d3wx0v1n3VLXL-CSP0Jv3XrFz1-zveur_NJQpbmkCAQyXezkqIRU)
- A cost effective solution for pavement crack inspection using cameras and deep neural networks
[Paper](https://doi.org/10.1016/j.conbuildmat.2020.119397)
- Pavement crack detection and recognition using the architecture of segNet
[Paper](https://doi.org/10.1016/j.jii.2020.100144)
- Guided Dual Network Based Transfer with an Embedded Loss for Lane Detection in Nighttime Scene
[Paper](https://ieeexplore.ieee.org/abstract/document/9345241?casa_token=czaCl-6sIKcAAAAA:l-XgxAsxoEz36s_-cI59etp03Thr9wNScUiHkiyhxTGK9rcyKYCkYpWTaaUmXtg58RWiAuqx7O4)

### Diffusion models
> 2024
- A controllable generative model for generating pavement crack images in complex scenes
[Paper](https://doi.org/10.1111/mice.13171)
- CrackDiffusion: A two-stage semantic segmentation framework for pavement crack combining unsupervised and supervised processes
[Paper](https://doi.org/10.1016/j.autcon.2024.105332)
- Improving detection of asphalt distresses with deep learning-based diffusion model for intelligent road maintenance
[Paper](https://doi.org/10.1016/j.dibe.2023.100315)
- Enhancing pavement crack segmentation via semantic diffusion synthesis model for strategic road assessment
[Paper](https://www.sciencedirect.com/science/article/pii/S2590123024010004)

### 3D models
> 2025
- On the Applicability of Multimodal Neural Network Methods for Determining the Quality of the Road Surface
[Paper](https://ieeexplore.ieee.org/abstract/document/11079337?casa_token=EFb8zxRYWM4AAAAA:qYWdOld1h8v1max2YARbdI2Bod4lGQ_gQKe0O2l5GAVvkq7oGC5qR9uZdZzlYMNhi8P5vsuqWE0)
- Meso-structural characterization of asphalt mixture via RAN-UNet segmentation and 3D reconstruction: Insights into FAM void evolution
[Paper](https://www.sciencedirect.com/science/article/pii/S0950061825040462)
- Construction and optimization of asphalt pavement texture characterization model based on binocular vision and deep learning
[Paper](https://www.sciencedirect.com/science/article/pii/S0263224125003057?casa_token=rrT35FP539kAAAAA:aU4_6p2h3VCBdX2fQbvEIBLPkp9iWM_zjygc-GN5drlA5hgu1r6tfYhg5Fs8ahy255clBgh28x9b)
- Aggregate-level 3D analysis of asphalt pavement deterioration using laser scanning and vision transformer
[Paper](https://www.mdpi.com/1424-8220/25/21/6756)
- On the Applicability of Multimodal Neural Network Methods for Determining the Quality of the Road Surface
[Paper](https://ieeexplore.ieee.org/abstract/document/11079337)
- Comparative Analysis of Upsampling Algorithms for Pavement Point Clouds: Toward 3D Pavement Distress Inspection
[Paper](https://ascelibrary.org/doi/abs/10.1061/JPEODX.PVENG-1830?casa_token=gDort96YlAsAAAAA:JjKCthdyW5VjNylLAKhCn7L84lcP2Oxd0rNs7NbgHUgJJSj7XLrkeSztNH3tIBr0y9GmK3SQ5V7-)
- Graph neural network-based 3D asphalt concrete pavement response modelling
[Paper](https://www.tandfonline.com/doi/abs/10.1080/10298436.2025.2464201?casa_token=YtWP6O0DPRMAAAAA:BB9nRNKs_V3T3SXvnidpHta4i2WQW8z5cIlMYeFF55FTt2Ig8FfzCxIeiAOiWJIuiQmmSsxGGsrdhEI)
- Intelligent Evaluation of Permeability Function of Porous Asphalt Pavement Based on 3D Laser Imaging and Deep Learning
[Paper](https://www.mdpi.com/2075-4442/13/7/291)
- A Multi-Resolution Attention U-Net for Pavement Distress Segmentation in 3D Images: Architecture and Data-Driven Insights
[Paper](https://www.mdpi.com/2227-7390/13/17/2752)
- 3D detection of pavement cracking utilizing a neural radiation field (NeRF) and semantic segmentation network
[Paper](https://www.sciencedirect.com/science/article/abs/pii/S0263224125006955?casa_token=g0aFIbCNb1MAAAAA:yigfs37T4SVk7-iXsNgz0OQVtpl0dudBhQqW41iIHIQ89A8QEUc9OmxXbONMR4nNKtnb2GevPJmv)
- Oriented Road Marking Detection in MLS Point Cloud Intensity Images Using Channel and Spatial Attention
[Paper](https://ieeexplore.ieee.org/abstract/document/10985801)
> 2024
- LiDAR-Based Automatic Pavement Distress Detection and Management Using Deep Learning and BIM
[Paper](https://doi.org/10.1061/JCEMD4.COENG-14358)
- Automated Concrete Pavement Slab Joint Detection Using Deep Learning and 3D Pavement Surface Images
[Paper](https://link.springer.com/article/10.1007/s42947-023-00290-2)
- PAN: Improved PointNet++ for Pavement Crack Information Extraction
[Paper](https://www.mdpi.com/2079-9292/13/16/3340)
- Pavement Point Cloud Upsampling Based on Transformer: Toward Enhancing 3D Pavement Data
[Paper](https://ieeexplore.ieee.org/abstract/document/10682468?casa_token=QfXCI5DahRsAAAAA:7IRRhJpQ20DU6ngatE8efjGZVZgLL1fiUnjnXJiJ-Z3AF7CAqqhhXux0YTK8Z1aVNYwYrpHW1n0)
- Deep Convolutional Neural Networks for Automated Road Damage Detection
[Paper](https://doi.org/10.1007/978-981-97-6222-4_12)
- Crack-U2Net: Multiscale Feature Learning Network for Pavement Crack Detection From Large-Scale MLS Point Clouds
[Paper](https://ieeexplore.ieee.org/abstract/document/10623842?casa_token=HL-ZjN1pOB4AAAAA:ysOVUCzMmmnA2SbbT4KEQFciCpsR0OWz71QwUDrBeBylq9-xfADLW2E6FRgkh9F3KzF6HlEXpgg)

> 2023
- Pavement Crack Detection Based on 3D Edge Representation and Data Communication With Digital Twins
[Paper](https://ieeexplore.ieee.org/abstract/document/9852817?casa_token=z5Au8Y8KJ08AAAAA:mXlOwSYVGWVpzH_2IKMbeD0jl55i0F0EkZrKpZozmI3yyqCBcWPN-t8_AIkEeTDv7yG2arzMw7Q)
- A Content-Adaptive Hierarchical Deep Learning Model for Detecting Arbitrary-Oriented Road Surface Elements Using MLS Point Clouds
[Paper](https://ieeexplore.ieee.org/abstract/document/10008051?casa_token=AOv08bpzlUcAAAAA:1hhb1yC0sBqWtY481t2d8A7qhYTIz8ZHvERawQtZA_5pm_LuXsz68FPAsz93OVFloRQ21dzvTYA)
- Deep Learning-Based Autonomous Road Condition Assessment Leveraging Inexpensive RGB and Depth Sensors and Heterogeneous Data Fusion: Pothole Detection and Quantification
[Paper](https://doi.org/10.1061/JPEODX.PVENG-1194)
- A novel approach for pavement distress detection and quantification using RGB-D camera and deep learning algorithm
[Paper](https://doi.org/10.1016/j.conbuildmat.2023.133593)

> 2022
- PCDNet: Seed Operation-Based Deep Learning Model for Pavement Crack Detection on 3D Asphalt Surface
[Paper](https://doi.org/10.1061/JPEODX.0000367)
- Advanced pavement distress recognition and 3D reconstruction by using GA-DenseNet and binocular stereo vision
[Paper](https://doi.org/10.1016/j.measurement.2022.111760)
- SHREC 2022: Pothole and crack detection in the road pavement using images and RGB-D data
[Paper](https://doi.org/10.1016/j.cag.2022.07.018)
- CCapFPN: A Context-Augmented Capsule Feature Pyramid Network for Pavement Crack Detection
[Paper](https://ieeexplore.ieee.org/abstract/document/9257183)

> 2021
- Capsule-Based Networks for Road Marking Extraction and Classification From Mobile LiDAR Point Clouds
[Paper](https://ieeexplore.ieee.org/abstract/document/9087859?casa_token=vO5DjIgjh80AAAAA:dgcD_597nQdp7aW97ef7oIYCDzEGg5_q71kE628i9R5i3fY13Zuzi1aCf5t3JiBWpyqMB4XK6v8)

> 2020
- Crack Detection and Segmentation Using Deep Learning with 3D Reality Mesh Model for Quantitative Assessment and Integrated Visualization
[Paper](https://ascelibrary.org/doi/abs/10.1061/%28ASCE%29CP.1943-5487.0000890?casa_token=wim-LQRUxVUAAAAA%3AiNlUVs662dH-6XznZmh7UeE58AFxvvTTVvOXeErg1cWorhi5bCeS1j1tup1ZY5SKfCkjSjql5bLm)
- LiDAR-based lane marking extraction through intensity thresholding and deep learning approaches: A pavement-based assessment
[Paper](https://doi.org/10.5194/isprs-archives-XLIII-B3-2020-507-2020)

### PINN
> 2025
- Pavement Cracking Prediction Models Based on Deep Learning Physics-Informed Neural Network
[Paper](https://journals.sagepub.com/doi/full/10.1177/03611981251372087)

### Mamba
- GLoU-MiT: Lightweight Global-Local Mamba-Guided U-mix transformer for UAV-based pavement crack segmentation
[Paper](https://www.sciencedirect.com/science/article/pii/S1474034625002770?casa_token=o3HeAVUzCzAAAAAA:uiizuq2xIvDKDhtDrHaArKfg5DrMzqRR3KqaKTlV-EhZrWBVAUJ4Ym82bacG1CrN5S6cZgeSiLYz)

### GCN
> 2025
- Two-Branch Multiscale Context with Multi-View Spatial–Temporal Graph Convolutional Networks for Pavement Fatigue Cracking Prediction
[Paper](https://link.springer.com/article/10.1007/s11668-025-02291-8)
- Hybrid graph convolutional and deep convolutional networks for enhanced pavement crack detection
[Paper](https://www.sciencedirect.com/science/article/pii/S0952197625002271?casa_token=5ggeFSNDQBQAAAAA:M_rFlU63kF9TPqE6F-lhij58Tx4fOabb6ie7s1uj5YWLMbSzeEYuQ9aDJhnPwvz3TBW7V7_bySgF)
> 2022
- GCN-Based Pavement Crack Detection Using Mobile LiDAR Point Clouds
[Paper](https://ieeexplore.ieee.org/abstract/document/9508901)
- The Improvement of Automated Crack Segmentation on Concrete Pavement with Graph Network
[Paper](https://doi.org/10.1155/2022/2238095)

## Learning paradigms
### Transfer learning
> Foundation models
>> 2025
- PaveSAM–segment anything for pavement distress
[Paper](https://www.tandfonline.com/doi/full/10.1080/14680629.2024.2374863)
- Semi-supervised crack detection using segment anything model and deep transfer learning
[Paper](https://www.sciencedirect.com/science/article/pii/S0926580524006356)
- CLIP-Guided Cross-Modal Feature Fusion based Few-Shot Learning for Nighttime Pavement Defect Detection
[Paper](https://www.ieice.org/publications/proceedings/summary.php?iconf=MVA&session_num=O2-2&number=O2-2-2&year=2025)
- Evaluating Prompt-Guided Vision-Language Models for Crack Segmentation
[Paper](https://ieeexplore.ieee.org/abstract/document/11244601)
- Enhanced Crack Segmentation Using Meta’s Segment Anything Model with Low-Cost Ground Truths and Multimodal Prompts
[Paper](https://journals.sagepub.com/doi/full/10.1177/03611981251322484)
- Fine-tuning large vision model for multimodal fusion in asphalt pavement crack segmentation
[Paper](https://www.tandfonline.com/doi/full/10.1080/10298436.2025.2526158)
- An Integrated Framework with SAM and OCR for Pavement Crack Quantification and Geospatial Mapping
[Paper](https://www.mdpi.com/2412-3811/10/12/348)
> Classical models
>> 2025
- Interpretation and understanding of asphalt crack detection deep learning models using integrated gradient (I.G.) maps
[Paper](https://www.sciencedirect.com/science/article/pii/S2214509525004115)
- A Multi-Scale and CNN-Based Approach for Robust Crack Detection in Noisy Environments
[Paper](https://ieeexplore.ieee.org/abstract/document/11013365?casa_token=hxLHs9Wnl5cAAAAA:QPABQImUgZOCEtoxGjZUdOxjdOKXSpZa5o35s9JqJu4CfFNHwTxl8KmOeXRW7gSeUd6Q7hrz6Pk)
- Architecture for pavement pothole evaluation using deep learning, machine vision, and fuzzy logic
[Paper](https://www.sciencedirect.com/science/article/pii/S2214509525002384)
- Evaluation of RGB-D Image for Counting Exposed Aggregate Number on Pavement Surface Based on Computer Vision Technique
[Paper](https://link.springer.com/article/10.1007/s10921-024-01144-y)
- Nondestructive Detection of Road Defects Using YOLOv9 Neural Network and Transfer Learning
[Paper](https://link.springer.com/article/10.3103/S8756699025000010)
- Integrating Transfer Learning and U-Net for Accurate Detection and Segmentation of Asphalt Pavement Bleeding
[Paper](https://journals.sagepub.com/doi/full/10.1177/03611981251348446?casa_token=IYxmU6JHrK0AAAAA%3Ao6ce8YS3dbwUtLFIGV3XI10ej-Tqvvvk0yY9D5G5HS5IZITGkw_PURZp-8dTgzSyZJYRztEt8klLZiQ)
- Asphalt Pavement Distress Detection by Transfer Learning with Multi-head Attention Technique
[Paper](https://hrcak.srce.hr/327832)
- Modified MobileNetV2 transfer learning model to detect road potholes
[Paper](https://peerj.com/articles/cs-2519/)
- GAF-Net: A new automated segmentation method based on multiscale feature fusion and feedback module
[Paper](https://www.sciencedirect.com/science/article/pii/S0167865524003386?casa_token=kfAuknB2x3AAAAAA:tkBKvfM8l3XkT1tfNIjZ_NSUZ98LmgCgXUOrQwZqjH9FwxN_ABZaOHlzYdhvNWVSxOvfdPKuHcSx)
- Enhancing asphalt mix design with transfer learning and hybrid artificial intelligence
[Paper](https://www.sciencedirect.com/science/article/pii/S2214509525010563)
- Image-Based Pavement Pothole Detection System Using Deep Learning
[Paper](https://link.springer.com/chapter/10.1007/978-981-96-3725-6_26)
- Asphalt pavement deformation distress evaluation using deep learning
[Paper](https://www.tandfonline.com/doi/abs/10.1080/10298436.2025.2524738?casa_token=1tF4AFcz3xwAAAAA:iU_kRfAHK-s7cphpwiVqjbjO2IC1nUnsENwvn4a5JZZG36UhF92tY87h60Xloj_xK5o9EftlPIhvLkM)
- Smart Roadway Monitoring: Pothole Detection and Mapping via Google Street View
[Paper](https://link.springer.com/chapter/10.1007/978-3-031-85923-6_12)
>> 2024
- GoogleNet transfer learning with improved gorilla optimized kernel extreme learning machine for accurate detection of asphalt pavement cracks
[Paper](https://journals.sagepub.com/doi/full/10.1177/14759217231215419?casa_token=25WeP1bbInMAAAAA%3AglRR23e-R2gucPftO_LuyKoLBMauD5um0ceIF6WbH10foEEVKr-3f86LK6vjsJCOd-QCeuw2Qrhx3es)
- Evaluation and optimisation of pre-trained CNN models for asphalt pavement crack detection and classification
[Paper](https://doi.org/10.1016/j.autcon.2024.105297)
- Study of Semantic Segmentation Models for the Detection of Pavement Degradation Using Deep Convolutional Neural Networks
[Paper](https://doi.org/10.1007/978-3-031-75329-9_19)
- AUTOMATIC CRACK CLASSIFICATION ON ASPHALT PAVEMENT SURFACES USING CONVOLUTIONAL NEURAL NETWORKS AND TRANSFER LEARNING
[Paper](https://doi.org/10.36680/j.itcon.2024.055)
- Pothole Detection of Road Pavement by Modified MobileNetV2 for Transfer Learning
[Paper](https://doi.org/10.1007/978-981-97-3180-0_34)
- Pothole Road Detection and Recognition Based on Deep Learning
[Paper](https://ieeexplore.ieee.org/abstract/document/10743926?casa_token=A6thUI9ZJNYAAAAA:ZNLGhYFzCD_5V1NupMbRk8h8erMCRauEWdiRFTJl0A6IHrppST8yWVzTpO6DJpkM5nW103Uj6D0)
- Harnessing Deep Learning Techniques for Enhanced Detection and Classification of Cracks in Pavement Imagery
[Paper](https://doi.org/10.1016/j.procs.2024.05.045)
- Yolo and RetinaNet Ensemble Transfer Learning Detector: Application in Pavement Distress
[Paper](https://doi.org/10.1007/978-3-031-56998-2_3)
- Multilabel CNN Model for Asphalt Distress Classification
[Paper](https://ascelibrary.org/doi/10.1061/JCCEE5.CPENG-5500)
- Deep Learning Approaches for Road Damage Detection Using YOLOv8 and Custom Convolutional Neural Network
[Paper](https://ieeexplore.ieee.org/abstract/document/10913309)
- Revolutionizing Road Safety: AI-Powered Road Defect Detection
[Paper](https://ieeexplore.ieee.org/abstract/document/10486759)
- Classification of Asphalt Pavement Defects for Sustainable Road Development Using a Novel Hybrid Technology Based on Clustering Deep Features
[Paper](https://www.mdpi.com/2071-1050/16/22/10145)
>> 2023
- A Detection and Classification Method of Asphalt Pavement Crack based on Vision Transformer
[Paper](https://doi.org/10.1145/3656766.3656970)
- Automated classification and detection of multiple pavement distress images based on deep learning
[Paper](https://doi.org/10.1016/j.jtte.2021.04.008)
- Preprocessing of Crack Recognition: Automatic Crack-Location Method Based on Deep Learning
[Paper](https://doi.org/10.1061/(ASCE)MT.1943-5533.0004605)
- A Deep Learning-Based Object Detection Framework for Automatic Asphalt Pavement Patch Detection Using Laser Profiling Images
[Paper](https://doi.org/10.1007/978-3-031-44137-0_18)
- Pavement Transverse Cracking Detection Based on the Vehicle Vertical Acceleration Performed Via Transfer Learning and Wavelet Scattering Transform
[Paper](https://ieeexplore.ieee.org/abstract/document/10332812?casa_token=361kWAx1AVQAAAAA:MzLxWy_EPYf86FfQg6QsQzTr7dhosBbZfHYbGuTTB7H5h902SYgO7GIArVKvEfcl2AWouqoqfQY)
>> 2022
- Transfer learning based deep convolutional neural network model for pavement crack detection from images
[Paper](https://doi.org/10.22075/ijnaa.2021.24521.2762)
- Crack Detection and Classification in Moroccan Pavement Using Convolutional Neural Network
[Paper](https://doi.org/10.3390/infrastructures7110152)
- Optimization and sensitivity analysis of existing deep learning models for pavement surface monitoring using low-quality images
[Paper](https://doi.org/10.1016/j.autcon.2022.104332)
- Road Marking Damage Detection Based on Deep Learning for Infrastructure Evaluation in Emerging Autonomous Driving
[Paper](https://ieeexplore.ieee.org/abstract/document/9843894?casa_token=9_lxH5ud8ZkAAAAA:M9mEv7F0Dnu5Lz1WcdQ0eoMS1ukd_Zzk9I-GdKxmsj3xK6yuR6AOsc7BVnPlpyDXNnukpPJFzkI)
- Automatic crack detection in the pavement with lion optimization algorithm using deep learning techniques
[Paper](https://doi.org/10.1007/s00170-022-10724-z)
- Deep learning-based thermal image analysis for pavement defect detection and classification considering complex pavement conditions
[Paper](https://doi.org/10.3390/rs14010106)
- Asphalt Pavement Crack Image Screening by Transformer-Based Model
[Paper](https://ieeexplore.ieee.org/abstract/document/9853351?casa_token=kuncTjJtyL8AAAAA:Phnsc9MKpG90VKeT1iyNthSNH7tIcNlpn621CBt2WOjFrQujE2ju9f1-d8Wj9XFrS1YGc9NssGU)
- Transfer Learning-based Ensemble Deep Learning for Road Cracks Detection
[Paper](https://ieeexplore.ieee.org/abstract/document/9931581?casa_token=1o2UaaVPPhsAAAAA:fTx03jbwIT4Ot4lLpuLmAKOaqmPdkqlKxjiNdHK_tybSniAlgALaeQv5k-7JgRfQaCfQUJ9FLkI)
>> 2021
- Deep Learning-Based Pothole Detection System with Aerial Image
[Paper](https://ieeexplore.ieee.org/abstract/document/10487534)
- A State-of-the-Art Survey of Transfer Learning in Structural Health Monitoring
[Paper](https://ieeexplore.ieee.org/abstract/document/9664171?casa_token=yFUarIfEMqgAAAAA:L9T85YYseirSKSuRCgoeD9Geet9QaPwPTHY-zlBIaKtnot_c74iedA2wrIpfosdRDYixBT4XFA4)
- Evolving Pre-Trained CNN Using Two-Layers Optimizer for Road Damage Detection From Drone Images
[Paper](https://ieeexplore.ieee.org/abstract/document/9627890)
>> 2020
- Scale–Space Data Augmentation for Deep Transfer Learning of Crack Damage from Small Sized Datasets
[Paper](https://doi.org/10.1007/s10921-020-00715-z)
- An Efficient and Scalable Deep Learning Approach for Road Damage Detection
[Paper](https://ieeexplore.ieee.org/abstract/document/9377751?casa_token=WcR8LghC93EAAAAA:fLG3m-UD6kaIDpC2LvweCjVLReDUzcgOKATEBb9KPwrKs0hhKQ--jmCjBHInp7ToSmix1hiceZ4)

### Semi-supervised
> 2025
- Comparison of Deep Learning Methods and a Transfer-Learning Semisupervised Generative-Adversarial-Network Combined Framework for Pavement Crack Image Identification
[Paper](https://link.springer.com/article/10.1134/S1054661824701426)
> 2023
- A Semi-Supervised Learning Approach for Pixel-Level Pavement Anomaly Detection
[Paper](https://ieeexplore.ieee.org/abstract/document/10106612?casa_token=CPvPnGkD3DQAAAAA:VUer6aGRJ0_qxUNXjko-2E0tn0uAvLJWiUTfrF9JXmhKZFwrCScCewtBpJkuGAfSIqPXFBFFwoA)
> 2020
- Semi-Supervised Semantic Segmentation Using Adversarial Learning for Pavement Crack Detection
[Paper](https://ieeexplore.ieee.org/abstract/document/9032091)

### Weakly-supervised 
> 2025
- A weakly-supervised deep learning model for end-to-end detection of airfield pavement distress
[Paper](https://www.sciencedirect.com/science/article/pii/S2046043024000303)
> 2024
- A weakly-supervised transformer-based hybrid network with multi-attention for pavement crack detection
[Paper](https://www.sciencedirect.com/science/article/pii/S0950061823038527?via%3Dihub)
- A Pavement Crack Translator for Data Augmentation and Pixel-Level Detection Based on Weakly Supervised Learning
[Paper](https://ieeexplore.ieee.org/abstract/document/10557475?casa_token=HjQMyZYJdygAAAAA:SGIyjGXU5uth2GAsIYHqI5VRZh9DadOtI8DcaBi5rJne4_PR9RWrFt8sgbLxghn4s-M-iudETJY)
> 2023
- Weakly Supervised Patch Label Inference Networks for Efficient Pavement Distress Detection and Recognition in the Wild
[Paper](https://ieeexplore.ieee.org/abstract/document/10050387)
[Github](https://github.com/DearCaat/wsplin)
- Weakly supervised pavement crack semantic segmentation based on multi-scale object localization and incremental annotation refinement
[Paper](https://link.springer.com/article/10.1007/s10489-022-04212-w)
> 2022
- Weakly supervised convolutional neural network for pavement crack segmentation
[Paper](https://academic.oup.com/iti/article/doi/10.1093/iti/liac013/6798398)
- Investigation of pavement crack detection based on deep learning method using weakly supervised instance segmentation framework
[Paper](https://www.sciencedirect.com/science/article/pii/S0950061822027726?via%3Dihub)
> 2020
- Weakly supervised network based intelligent identification of cracks in asphalt concrete bridge deck
[Paper](https://www.sciencedirect.com/science/article/pii/S1110016820300910)

### Unsupervised/Self-supervised 
> 2025
- Efficient crack segmentation with multi-decoder networks and enhanced feature fusion
[Paper](https://www.sciencedirect.com/science/article/pii/S0952197625006979)
[Github](https://github.com/AmmarOkran/CrackMaster)
- A Generative Approach to Generalize Deep Learning Models for Pavement Distress Segmentation
[Paper](https://link.springer.com/article/10.1007/s42421-025-00118-4)
- CL-PSDD: Contrastive Learning for Adaptive Generalized Pavement Surface Distress Detection
[Paper](https://ieeexplore.ieee.org/abstract/document/10843152)
- Unsupervised pavement rutting detection using structured light and area-based deep learning
[Paper](https://www.sciencedirect.com/science/article/pii/S0926580525002754)
- Pavement Crack Segmentation Based on Synthetic Data Sets and Unsupervised Domain Adaptation
[Paper](https://ascelibrary.org/doi/abs/10.1061/JCCEE5.CPENG-6675?casa_token=YgrE5gGsKCgAAAAA:KAOZps4evn-qHJxejMqVKJIZ9xJ86NMmHfEmy9CkU4MnN7TfdO8HI7eMqKnEK2lK9gB9g_k-H_py)
- A Pavement Crack Registration and Change Identification Method Based on Unsupervised Deep Neural Network
[Paper](https://ieeexplore.ieee.org/abstract/document/10766352)
- Photogrammetry-Driven Detection of Structural Peeling in Joints and Corners of Rigid Pavements Using an Unsupervised Learning Meta-Architecture
[Paper](https://ieeexplore.ieee.org/abstract/document/10918994/)
- The remote sensing method for large-scale asphalt pavement aging assessment with automated sample generation and deep learning
[Paper](https://www.nature.com/articles/s41598-025-29966-4)
- A Spatial Contexts-Informed Self-Supervised Learning Approach for Pavement Distress Segmentation
[Paper](https://ieeexplore.ieee.org/abstract/document/11192102?casa_token=FkmFN_yX1UQAAAAA:sWilsM-IiRQCoK_13PLZe9y2TqshPOiuFEjaV9DCIUlKT7M4FXwvj8M4e6SJaGviQ0diY1CE5kQ)
> 2024
- A Self-Supervised Learning Approach to Road Anomaly Detection Using Masked Autoencoders
[Paper](https://ascelibrary.org/doi/10.1061/9780784485538.047)
- An Unsupervised Learning Approach for Pavement Distress Diagnosis via Siamese Networks
[Paper](https://ieeexplore.ieee.org/abstract/document/10769539)
- Two-stage framework with improved U-Net based on self-supervised contrastive learning for pavement crack segmentation
[Paper](https://doi.org/10.1016/j.eswa.2023.122406)
> 2022
- Pavement anomaly detection based on transformer and self-supervised learning
[Paper](https://doi.org/10.1016/j.autcon.2022.104544)
> 2021
- Memory-augment convolutional Autoencoder for unsupervised pavement crack classification
[Paper](https://ieeexplore.ieee.org/abstract/document/9727812/)
- Unsupervised Deep Learning for Road Crack Classification by Fusing Convolutional Neural Network and K_Means Clustering
[Paper](https://ascelibrary.org/doi/10.1061/JPEODX.0000322)
> 2020
- Unsupervised Pixel-level Crack Detection Based on Generative Adversarial Network
[Paper](https://doi.org/10.1145/3404716.3404720)

### Reinforce learning 
> 2024
- Pavement Crack Detection Algorithm Based on Reinforcement Learning and Traditional Supervised Learning
[Paper](https://www.spiedigitallibrary.org/conference-proceedings-of-spie/13089/130890U/Pavement-crack-detection-algorithm-based-on-reinforcement-learning-and-traditional/10.1117/12.3021180.full)
> 2021
- Intelligent preprocessing selection for pavement crack detection based on deep reinforcement learning
[Paper](https://doi.org/10.18293/SEKE2021-062)

### Ensemble learning
> 2025
- Enhancing Marshall stability of asphalt concrete using a hybrid deep neural network and ensemble learning
[Paper](https://www.sciencedirect.com/science/article/pii/S221450952500960X)
> 2024
- An Ensemble Learning Approach With Attention Mechanism for Detecting Pavement Distress and Disaster-Induced Road Damage
[Paper](https://ieeexplore.ieee.org/abstract/document/10517904?casa_token=zr8BPAtzo9QAAAAA:bdSOXUQH-ZcRn4rECNOTlGAOH41Vw-qt6C_PeFRWj7D1QbLDOCDIK32QcBSE3uGj7fdUE03Wpfg)

## Inference acceleration
> 2025
- YOLOv11n-MG: A Road Disease Detection Algorithm Based on Lightweight Feature Extraction and Global Attention Mechanism
[Paper](https://ebooks.iospress.nl/doi/10.3233/ATDE250776)
- An ultra-lightweight network combining Mamba and frequency-domain feature extraction for pavement tiny-crack segmentation
[Paper](https://www.sciencedirect.com/science/article/pii/S0957417424028082?casa_token=v0qmkNBXKqcAAAAA:ncO-cxeePAlIdRlJba9gqtnDScFQlKaV_7U63v-sQ2I_0IIBoEp79D7rM0CiRlV-Sq6Tp1yvpI3z)
- LMD_YOLO: A Lightweight and Efficient Model for Pavement Defects Detection
[Paper](https://ieeexplore.ieee.org/abstract/document/10949187)
- Real-Time Road Damage Detection Using an Optimized YOLOv9s-Fusion in IoT Infrastructure
[Paper](https://ieeexplore.ieee.org/abstract/document/10883340?casa_token=S18wx9iAfCsAAAAA:RjFopFRPzeOzgCyN1KpMqwRRx_fY5Rfq22v0Cpi87fCpHoV-Rpuoieqdid1RW-k5UjJ-dPoKpmA)
- LPDDN: An Embedded Real-Time Pavement Defect Detection Model Under Computationally Constrained Conditions
[Paper](https://link.springer.com/chapter/10.1007/978-3-032-03632-2_2)
- L-YOLO-HR: implementing lightweight and efficient pavement distress detection by enhancement of the spatial information extractions of high-resolution features
[Paper](https://iopscience.iop.org/article/10.1088/2631-8695/ae0f01/meta)
- YOLOv8n-SBP: A Lightweight and Efficient Model for Pavement Distress Detection
[Paper](https://ascelibrary.org/doi/full/10.1061/JPEODX.PVENG-1815)
-MDCCM: a lightweight multi-scale model for high-accuracy pavement crack detection
[Paper](https://link.springer.com/article/10.1007/s11760-025-04064-0)
- Deep Learning-Based Lightweight Road Disease Detection Approach
[Paper](https://ieeexplore.ieee.org/abstract/document/11047837?casa_token=d6KPYRzBrpIAAAAA:_DdlO2FO6xZw3tdC6VhBZifjMChn8x8dfUCaJqypvp6VmlPWN5oCvg0BJUcIoV6GYBdUeRFOR6k)
- Lightweight Deep Convolutional Neural Network for Pavement Crack Recognition with Explainability Analysis
[Paper](https://link.springer.com/chapter/10.1007/978-3-031-82377-0_1)
- RT-DETR-Pothole: Lightweight Real-Time Detection Transformers for Improved Road Pothole Detection
[Paper](https://iopscience.iop.org/article/10.1088/1742-6596/3022/1/012003/meta)
- Advanced lightweight deep learning vision framework for efficient pavement damage identification
[Paper](https://www.nature.com/articles/s41598-025-97132-x)
- Real-time pavement distress detection based on deep learning and visual sensors
[Paper](https://www.tandfonline.com/doi/abs/10.1080/14680629.2024.2426034?casa_token=sPi3nlDcPeUAAAAA:iAYrFYH9qISq6FAdQDQaeOKdfdqGLfGe_YXJjpGVjhySnUQchj9LT219Yeuwwo6Fqlj9gx8TRWWFFgM)
- A Real-Time Road Damage Detection System for IoT Edge Devices Using Lightweight Deep Learning Models
[Paper](https://ieeexplore.ieee.org/abstract/document/11111694?casa_token=5A4IiiP1E60AAAAA:HqKob9Psngotd2XXwGGPAHvzSFuYYURDOKEsduy8j9kks1bkAGKcQJcR-AqetWFO7Xfcevbb4K8)
- Robust and Real-time Road Crack Detection through Collaborative Dual-Branch Learning on Robotic Sensing Platform
[Paper](https://ieeexplore.ieee.org/abstract/document/11139795?casa_token=x-Nw_FpdNjIAAAAA:GCDLZA6TA1woAwXjfJkwdd0mDGw91m6vDvAYtgi-sox_qwHu8G_ayKPKQMZOIMgWbwdPcrTJuqE)
- The Real-Time Pavement Distress Detection System Based on Edge-Cloud Collaborative Computing
[Paper](https://ieeexplore.ieee.org/abstract/document/10919103?casa_token=spYmYdQWdiQAAAAA:Rr1R-zXQ_lobJJJCDSUnF-_rXgXS_zaBF6sXLnUpoSP7hQE-geq1lC8CZyFMWsWoGrtw1_ZxC7g)
> 2024
- Deployment strategies for lightweight pavement defect detection using deep learning and inverse perspective mapping
[Paper](https://www.sciencedirect.com/science/article/pii/S0926580524004187)
- Pavement Distress Detection Using YOLO and Faster RCNN on Edge Devices
[Paper](https://doi.org/10.1007/978-981-99-9342-0_26)
- YOLO9tr: a lightweight model for pavement damage detection utilizing a generalized efficient layer aggregation network and attention mechanism
[Paper](https://link.springer.com/article/10.1007/s11554-024-01545-2)
- Lightweight convolutional neural network driven by small data for asphalt pavement crack segmentation
[Paper](https://doi.org/10.1016/j.autcon.2023.105214)
- Design of a Real-time Detection System for Potholes and Bumps Using Deep Learning
[Paper](https://doi.org/10.1109/REM63063.2024.10735479)
- A Lightweight Network with Dual Encoder and Cross Feature Fusion for Cement Pavement Crack Detection
[Paper](https://doi.org/10.32604/cmes.2024.048175)
- Research on Rapid Detection and Identification Technology of Pavement Defects based on Target Detection Algorithm
[Paper](https://ieeexplore.ieee.org/abstract/document/10958086?casa_token=hHBqMgDafkwAAAAA:Dbdu_y_HAYAKu6Wu-vD4tmrv3cvXGYc3WVManGiCBmS2lUwD8xRNz2DQ4wAUonA2FYM7Ql3Zr6w)
- Cutting-Edge Deep Learning Models for Real-Time Pothole Detection and Localization in Challenging Road Conditions
[Paper](https://ieeexplore.ieee.org/abstract/document/10581208?casa_token=2PcxI0zTrvoAAAAA:CxS43aIHqtTS2XIuK1IrfOwWA7hS_zyU1eDlyTpjauSYl6UBpNVlNKTuGIcSs2aIiq89ExsDSyc)
- Multi-Scale Semantic Map Distillation for Lightweight Pavement Crack Detection
[Paper](https://ieeexplore.ieee.org/abstract/document/10565299?casa_token=TAc-KLSReLYAAAAA:zw8qq2oekZDlqXyBGAEhiOKmKIo9idIsnp9g1PpybSPQrvQpsfAY-uLX4if7Tq4E_UGkH3FNDAc)
- Real-Time Road Analysis System using Mems Data with IoT Application
[Paper](https://ieeexplore.ieee.org/abstract/document/10493936?casa_token=xsTgbr7_vFsAAAAA:NC4BbLvZsCuViT8K5PDJaThKFm_A2EbhChKm9Mo9J9Ql8dvhL6h1Scmf8sbbmOUl-3MGy0rS2p8)
- A lightweight detection method of pavement potholes based on binocular stereo vision and deep learning
[Paper](https://doi.org/10.1016/j.conbuildmat.2024.136733)
- A lightweight ground crack rapid detection method based on semantic enhancement
[Paper](https://www.cell.com/heliyon/fulltext/S2405-8440(24)10813-4)
- A lightweight feature attention fusion network for pavement crack segmentation
[Paper](https://onlinelibrary.wiley.com/doi/full/10.1111/mice.13225)
- AI-Driven Approach for Automated Real-Time Pothole Detection, Localization, and Area Estimation
[Paper](https://journals.sagepub.com/doi/full/10.1177/03611981241246993?casa_token=TMvgUIe9e7UAAAAA%3Ac92v84aSxZxQJJg67ve51UqfR75A8wuYPvVA0UPhUMN6dcSrCRW5Eml0T9xJz6ZrWOQZHYGBO9ChaPw)
- Real-Time Pavement Crack Detection Based on Artificial Intelligence
[Paper](https://d1wqtxts1xzle7.cloudfront.net/118702392/3776-libre.pdf?1728261002=&response-content-disposition=inline%3B+filename%3DReal_Time_Pavement_Crack_Detection_Based.pdf&Expires=1770452376&Signature=XfPmjK-9srKQxgOkPhb1J9kIwZ6QfSIlXEZWkpk0Jh9T58b~ytDpwTWoz8Y5Q96WNAzM5xCz~fmXcaBGrvcRidkf9cruInDyTMqbwn754O8OQe4nLJpWlb9Vvu-P8ipwrSqoaNV2jtA2E9vB6M1GpYlmGb4uT4-QfzM-XTh~y-4ka60g6F9HiC1wtQb2A0eKHz9Qhnv2K~9Fr656iqgjzlFeU42JFFqFMVor5QsGlEJO0sG0aF~OroPLNQ5UyRzg5TnPc1p-OdEY9LPjghzQIeBgTvoNJd4IsDtkOw0J4XyXvNdNwVRbQ6iP9JNoSyjyWO0M7AYPW5qFUDj-Nx-aCA__&Key-Pair-Id=APKAJLOHF5GGSLRBV4ZA)
- A Real-Time Road Surface Identification and Tracking Based on Raspberry PI Assisted IoT Enabled Image Processing Scheme
[Paper](https://ieeexplore.ieee.org/abstract/document/10568900)
- Real Time Road Lane Detection and Vehicle Detection on YOLOv8 with Interactive Deployment
[Paper](https://ieeexplore.ieee.org/abstract/document/10847549?casa_token=nq64qQn-JBoAAAAA:GYmWOYSp7niyDnwNin8LiadcT3peSOFKEdeRZano_HGO000nQyYQrG_TT2eYQlXc7fm4WX8GR7w)
> 2023
- Vision Image Monitoring on Transportation Infrastructures: A Lightweight Transfer Learning Approach
[Paper](https://ieeexplore.ieee.org/abstract/document/9716851?casa_token=1LOz5ht7akgAAAAA:qA0MYCfmVjTxzteJP5IY1Nojn7pkNuELtuR8scmNKSSfVbzt8d-SnzPtb_uEzP0-nPGWZAR8BPk)
- Real time road defect monitoring from UAV visual data sources
[Paper](https://doi.org/10.1145/3594806.3596561)
- Automated Detection of Pavement Manhole on Asphalt Pavements with an Improved YOLOX
[Paper](https://doi.org/10.1061/JITSE4.ISENG-2313)
- ECSNet: An Accelerated Real-Time Image Segmentation CNN Architecture for Pavement Crack Detection
[Paper](https://ieeexplore.ieee.org/abstract/document/10214472?casa_token=zh-kNhlW5skAAAAA:7v25X4C0ecZjW6DstxJDeNh-Ii8AvmH005MQMqCKRqmxKJP4P5TRzEsP2NhMJg48LcBzVikwnsc)
- Lightweight computer vision based asphalt pavement crack visualization detection
[Paper](https://ieeexplore.ieee.org/abstract/document/10248599?casa_token=W527RjSEuioAAAAA:vH0TC6DX1JsKhzMOy0CEPcPHy6_kq0lbV_wVB3oppcd0I5YKlYo4zCQiAurohcmr3Xp_RbB9XEI)
- Road Marking Real-Time Detection with a Single Stage Object Detector
[Paper](https://ieeexplore.ieee.org/abstract/document/10398733?casa_token=59n9XkjVk-sAAAAA:a-TsaNy0_FnNW3hicN4leE0cHuXt0d3KBlMRdxjys39Ab9IWYyW30sS-gbRrA-oBa3qZN7mdICM)
- A Lightweight Road Crack and Damage Detection Method Using Yolov5s for IoT Applications
[Paper](https://ieeexplore.ieee.org/abstract/document/10233422?casa_token=o75i5w6SGYMAAAAA:onZKfnnAmxWRjyyH-f2Sb8qzwucr1fOF_l20J7KtE3cBh9nBL7OhEn1NLRh2TnJCP_p-j6AWgYU)
> 2022
- Efficient pavement distress classification via deep patch soft selective learning and knowledge distillation
[Paper](https://ietresearch.onlinelibrary.wiley.com/doi/10.1049/ell2.12570)
- LLDNet: A Lightweight Lane Detection Approach for Autonomous Cars Using Deep Learning
[Paper](https://doi.org/10.3390/s22155595)
- RIIAnet: A Real-Time Segmentation Network Integrated with Multi-Type Features of Different Depths for Pavement Cracks
[Paper](https://doi.org/10.3390/app12147066)
- Improvement of Lightweight Convolutional Neural Network Model Based on YOLO Algorithm and Its Research in Pavement Defect Detection
[Paper](https://doi.org/10.3390/s22093537)
- Pothole Detection Using Deep Learning: A Real-Time and AI-on-the-Edge Perspective
[Paper](https://doi.org/10.1155/2022/9221211)
- A Lightweight Selective Feature Fusion and Irregular-Aware Network for Crack Detection Based on Federated Learning
[Paper](https://ieeexplore.ieee.org/abstract/document/9991509)
- Implementation of a Real-time Uneven Pavement Detection System on FPGA Platforms
[Paper](https://ieeexplore.ieee.org/abstract/document/9869054?casa_token=9Vp5KSuFCPEAAAAA:ePhhAtVJTsjFu-1ucP6SrN3jXxagtfZJh5EcR8mLxr-2BhiRlm3WNcpW_hpT15zKy8cVY43nJGI)
- LightAUNet: A Lightweight Fusing Attention Based UNet for Crack Detection
[Paper](https://ieeexplore.ieee.org/abstract/document/9886163?casa_token=NC-NqvwoUbkAAAAA:FDa1yqIbjxHO96OOkd5j6wFyAtrz09f_rV_aFU5QyP3VgO3OCnNpyzbRDfMnMcx5fzuYjRwQEPE)
- Research on intelligent inspection technologies of expressway maintenance based on edge computing
[Paper](https://ieeexplore.ieee.org/abstract/document/9927651?casa_token=0ulKjBrw-LsAAAAA:_lV6ZTGDfN1u18Mbb76JSCvqxMRFQJdwisXRiMf7KNy5nvj23BBJAc5pONHzZBHoaFzNzsbWlVg)
- Real-Time Sidewalk Crack Identification and Classification based on Convolutional Neural Network using Thermal Images
[Paper](https://ieeexplore.ieee.org/abstract/document/10029202?casa_token=4XxkmaIKyDoAAAAA:zoDeMMEKjQyQ8JLi5CU0UlGx4OFbmYVoJxIluhHGJReKSpdihsvEBdGhz9OHk6R8FbGCO0KIQvs)
> 2021
- Deep Learning-Based Real-Time Crack Segmentation for Pavement Images
[Paper](https://doi.org/10.1007/s12205-021-0474-2)
- Automatic pixel-level pavement crack recognition using a deep feature aggregation segmentation network with a scse attention mechanism module
[Paper](https://doi.org/10.3390/s21092902)
- Implementation of pavement defect detection system on edge computing platform
[Paper](https://doi.org/10.3390/app11083725)
- MobileCrack: Object Classification in Asphalt Pavements Using an Adaptive Lightweight Deep Learning
[Paper](https://doi.org/10.1061/JPEODX.0000245)





