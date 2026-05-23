# Rex-Omni-windows-Q4-quantization
Q4 quantization implementation in windows system for the CVPR2026 paper[Detect Anything via Next Point Prediction]  

The reference paper and sample project at [https://github.com/IDEA-Research/Rex-Omni]

<img width="1866" height="430" alt="logo" src="https://github.com/user-attachments/assets/26c30746-e30e-46a8-9472-5e085ee53a93" />

## 1.windows environment setting up
According to the guide in cuda12.8 windows system.
First and foremost, only Ampere GPUs and newer is OK.
1) conda create -n rexomni_GPU python=3.10 -y
2) conda activate rexomni_GPU
3) pip install torchvision==0.22.0+cu128 --index-url https://download.pytorch.org/whl/cu128
4) pip install psutil [this for flash-attn install]
5) pip install bitsandbytes [this for Q4 quantization]
6) pip install -r requirements.txt
7) pip install flash-attn==2.7.4.post1 --no-build-isolation [This step cost much time, My environment is Ultra9-285K and Nvidia-5090, this cost almost 5-hours]
9) pip install -v -e .
Then the final list is:
<img width="1842" height="1432" alt="image" src="https://github.com/user-attachments/assets/0d6a8248-e348-4b4d-949d-ae435161eecb" />
<img width="1840" height="1416" alt="image" src="https://github.com/user-attachments/assets/23f38826-f650-4f91-af5f-03bd3138f013" />

## 2.demo evaculation
As the author mentioned, we can use the "python tutorials/detection_example/detection_example.py" to demo this installation
<img width="2986" height="1412" alt="image" src="https://github.com/user-attachments/assets/59178560-8d6b-4fce-896e-02e4a9f6fc9b" />
And the running result satisfyed the original one. and we can find the memory cost almost 10GB in nvidia-5090 card.
<img width="3052" height="1628" alt="image" src="https://github.com/user-attachments/assets/45a63808-8b23-4ba7-bc12-a6e0769094d8" />

## 3. Q4 quantization in windows 
To better memory cost, we can modified the file: rex_omni\wrapper.py
<img width="3108" height="1604" alt="image" src="https://github.com/user-attachments/assets/c11ceb4a-f856-467b-b29e-a6cf246383db" />
<img width="3098" height="1712" alt="image" src="https://github.com/user-attachments/assets/23c9d627-1a39-4d98-bcf1-7e5055ceb58e" />
This new file I will upload to this project.

## 4. Q4 quantization evaculation
We create rex_omni_api_server.py and rex_omni_client.py according to the OpenAI API based on FastAPI.  

We start the server: python rex_omni_api_server.py --model_path IDEA-Research/Rex-Omni or python rex_omni_api_server.py --model_path "C:\Users\Administrator\.cache\huggingface\hub\models--IDEA-Research--Rex-Omni\snapshots\0e5693d24657f6c0e091008dd6809bb1bd28988c"
<img width="1866" height="1020" alt="image" src="https://github.com/user-attachments/assets/bec53e60-6d8c-4405-91e4-52eb3c3c2b32" />
we found the momory cost only 7685MB after Q4 quantization,and the client is rex_omni_client.py.The command is:
1) python rex_omni_client.py --image boys.jpg --categories "person"
<img width="3066" height="1646" alt="image" src="https://github.com/user-attachments/assets/f66c5f1c-3255-4d1b-81a2-3bf0a7516bcd" />
2) python rex_omni_client.py --image boys.jpg --categories "boys holding microphone, boy playing piano,the fourguitars on the wall,the guitar in someone'shand"
<img width="3088" height="1628" alt="image" src="https://github.com/user-attachments/assets/29542fe7-e714-4c86-9a39-dac3279f282b" />

## Thanks
Thanks for their extremelly perfect work.  

@misc{jiang2025detectpointprediction,
      title={Detect Anything via Next Point Prediction}, 
      author={Qing Jiang and Junan Huo and Xingyu Chen and Yuda Xiong and Zhaoyang Zeng and Yihao Chen and Tianhe Ren and Junzhi Yu and Lei Zhang},
      year={2025},
      eprint={2510.12798},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2510.12798}, 
}



