# Brain Tumor Classification System (BTCS)

## 🧠 AI System Design Course Project

An intelligent web-based diagnostic tool that leverages deep learning to classify brain tumors from MRI scans. The system runs entirely in the browser using ONNX Runtime, ensuring privacy and accessibility.

<p align="center">
  <img width="631" alt="BTCS AI analysis report showing a Glioma classification with confidence score and a probability distribution across all four classes" src="https://github.com/user-attachments/assets/3e6bad0a-713f-41f3-a654-a5e7aa9c9264" />
</p>

<p align="center">
  <img alt="React" src="https://img.shields.io/badge/React-19-61DAFB?logo=react&logoColor=white" />
  <img alt="Vite" src="https://img.shields.io/badge/Vite-7-646CFF?logo=vite&logoColor=white" />
  <img alt="Tailwind CSS" src="https://img.shields.io/badge/Tailwind_CSS-3-38BDF8?logo=tailwindcss&logoColor=white" />
  <img alt="ONNX Runtime" src="https://img.shields.io/badge/ONNX_Runtime-Web-005CED?logo=onnx&logoColor=white" />
</p>

## 📑 Table of Contents

- [Features](#-features)
- [Tumor Classification Types](#tumor-classification-types)
- [Getting Started](#-getting-started)
- [How to Use](#-how-to-use)
- [Technology Stack](#️-technology-stack)
- [Project Structure](#-project-structure)
- [Model Details](#-model-details)
- [Disclaimer](#️-disclaimer)
- [Development](#-development)
- [Troubleshooting](#️-troubleshooting)
- [Authors](#-authors)
- [License](#-license)

## ✨ Features

- **🎯 Real-time AI Classification**: Instant brain tumor classification with confidence scores
- **🔒 Privacy-First**: All processing happens locally in your browser — no data is sent to servers
- **⚡ Fast Processing**: YOLOv8 model optimized for quick inference (~9ms)
- **📊 Detailed Analytics**: Probability distribution across all four classes
- **🎨 Modern UI**: Beautiful, responsive interface built with React and Tailwind CSS
- **📱 Mobile Friendly**: Works seamlessly on desktop, tablet, and mobile devices

## Tumor Classification Types

The system classifies each MRI scan into one of four classes: three tumor types, or no tumor.

1. **Glioma** — A tumor in glial cells of the brain and spinal cord
2. **Meningioma** — A tumor in the membranes surrounding the brain
3. **Pituitary** — An abnormal growth in the pituitary gland
4. **No Tumor** — Healthy brain tissue with no abnormalities

## 🚀 Getting Started

### Prerequisites

- Node.js (v16 or higher)
- npm or yarn

### Installation & Running

1. Clone the repository:

   ```bash
   git clone https://github.com/AliyahAlabdali/BTCS-Project.git
   cd BTCS-Project
   ```

2. Install dependencies:

   ```bash
   npm install
   ```

3. Ensure `model.onnx` is in the `public/` folder.

4. Start the development server:

   ```bash
   npm run dev
   ```

5. Open the local URL shown in your terminal (usually [http://localhost:5173](http://localhost:5173)).

### Build for Production

```bash
npm run build     # Create an optimized production build in dist/
npm run preview   # Preview the production build locally
```

## 📋 How to Use

1. **Upload MRI Scan**: Click or drag an MRI scan image (JPG/PNG format) into the upload box
2. **Run Analysis**: Click the "Run Analysis" button
3. **View Results**: Get instant classification results with probability scores
4. **Analyze Another**: Click "Analyze Another" to process a new image

## 🏗️ Technology Stack

- **Frontend**: React 19, JavaScript, Tailwind CSS
- **AI/ML**: ONNX Runtime Web, YOLOv8 Model
- **Build Tool**: Vite 7
- **Icons**: Lucide React
- **Styling**: PostCSS, Autoprefixer

## 📁 Project Structure

```
BTCS-Project/
├── src/
│   ├── App.jsx              # Main application component
│   ├── App.css              # Application styles
│   ├── main.jsx             # Entry point
│   ├── index.css            # Global styles
│   └── assets/              # Images and assets
├── public/
│   ├── model.onnx           # Pre-trained YOLOv8 model
│   └── ort-wasm-*.wasm      # ONNX Runtime WASM files
├── index.html               # HTML template
├── vite.config.js           # Vite configuration
├── tailwind.config.js       # Tailwind CSS config
├── postcss.config.js        # PostCSS config
├── eslint.config.js         # ESLint config
└── package.json             # Project dependencies
```

## 🤖 Model Details

- **Architecture**: You Only Look Once version 8 (YOLOv8)
- **Input**: 224×224 RGB images
- **Output**: 4 class probabilities (Glioma, Meningioma, Pituitary, No Tumor)
- **Accuracy**: ~79%
- **Model Size**: ~1.45 MB
- **Inference Time**: ~9ms

## ⚖️ Disclaimer

⚠️ **For Educational and Research Use Only**

This AI system is designed for educational purposes and should **NOT** be used as a primary diagnostic tool. Always consult a certified radiologist for medical diagnosis. The accuracy of predictions depends on image quality and input data.

## 📚 Development

### Code Quality

The project uses ESLint for code quality and follows React best practices. Run the linter with:

```bash
npm run lint
```

## 🛠️ Troubleshooting

### Model not loading?

- Ensure `model.onnx` is in the `public/` folder
- Check the browser console (F12) for detailed error messages
- Clear browser cache and reload

### Slow inference?

- The first inference may be slower due to WASM initialization
- Subsequent inferences should be faster
- Check your browser's hardware acceleration settings

## 👤 Authors

- **Aliyah Alabdali**
- **Renad Alharthi**
- **Rahaf Almalki**
- **Rawan Alahmadi**

## 📄 License

This project is provided for educational purposes.

---

**Last Updated**: December 2025 &nbsp;•&nbsp; **Status**: ✅ Final Version — Production Ready
