# Look Before You Retrieve: demo site

This branch holds only the demo website for our project (Group 12, 04-655 AI for Engineers, CMU-Africa). The research code and results live on `main`.

- **What it does:** upload a chest X-ray (or pick a study X-ray), ask a question and press send. The assistant first checks whether the image shows enough visible evidence, and only then reads past reports and answers. "Show all 4 experiments" compares the four approaches we tested.
- **Where the answers come from:** they are the recorded results from our experiments: MedGemma 1.5 4B on all 36 study X-rays, and Claude Opus 4.7, Opus 5.5 and Fable 5.2 on the 10 pilot X-rays. The page recognises which study X-ray was uploaded.
- **Run it locally:** `python3 -m http.server` in this folder, then open http://localhost:8000.
- **Data:** X-rays and questions from [MedVIGIL](https://huggingface.co/datasets/jhq0709/MedVIGIL) (CC BY-NC-SA 4.0); past reports from [IU-Xray / Open-i](https://openi.nlm.nih.gov/faq).
