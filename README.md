# PaddleOCR v5 FastAPI Server

A FastAPI-based OCR server using PaddleOCR v5 that supports Traditional Chinese (zh-tw), Simplified Chinese (zh-cn), and English text recognition.

## Features

- **Multi-language support**: Traditional Chinese, Simplified Chinese, and English
- **RESTful API**: Easy to integrate with any application
- **High accuracy**: Using PaddleOCR v5 with PP-OCRv5 models
- **Multiple image formats**: Supports JPG, JPEG, PNG, BMP, TIFF, WEBP
- **JSON response**: Structured output with text, confidence scores, and bounding boxes
- **CORS enabled**: Can be accessed from web browsers

## Model Accuracy

The PaddleOCR PP-OCRv5 model provides excellent accuracy:

- **English Text**: 95-98% confidence on clear printed text
- **Traditional Chinese**: 94-98% confidence on standard fonts
- **Simplified Chinese**: 95-98% confidence on standard fonts
- **Mixed Language**: Handles mixed Chinese-English text well
- **Numbers & Symbols**: High accuracy on digits and common symbols

### Performance Characteristics:
- Handles various text orientations (horizontal, vertical, rotated)
- Works well with different font sizes (recommended: 16px or larger)
- Good performance on both printed and digital text
- Can handle handwritten text (with lower confidence)
- Robust against slight image noise and compression artifacts

### Optimal Conditions:
- Clear, high-contrast text (dark text on light background)
- Resolution: 300 DPI or higher for scanned documents
- Image size: Works best with images 800px or wider
- Avoid extreme angles or perspective distortion

## Installation

### Prerequisites

- Python 3.9 or higher
- Windows/Linux/macOS

### Setup

1. Clone or download this repository

2. Create a virtual environment:
```bash
python -m venv venv

# On Windows:
venv\Scripts\activate

# On Linux/Mac:
source venv/bin/activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

## Running the Server

### Development

Run the server directly:
```bash
python main.py
```

The server will start on port **4004** by default.

### Production

For production deployment, use uvicorn with multiple workers:
```bash
uvicorn main:app --host 0.0.0.0 --port 4004 --workers 4
```

## API Endpoints

### 1. Root Endpoint
- **GET** `/`
- Returns API information and available endpoints

### 2. Health Check
- **GET** `/health`
- Returns server health status

### 3. OCR Endpoint
- **POST** `/ocr`
- Performs OCR on uploaded image
- **Request**: Multipart form data with image file
- **Response**: JSON with recognized text and metadata

#### Example Response:
```json
{
  "success": true,
  "message": "OCR completed successfully",
  "text_boxes": [
    {
      "text": "Hello World",
      "confidence": 0.95,
      "position": [[x1,y1], [x2,y2], [x3,y3], [x4,y4]]
    }
  ],
  "full_text": "Hello World",
  "processing_time": 1.23
}
```

## Usage Instructions

### Server Startup
Once the server is running on port 4004, you can access:
- API Documentation: http://localhost:4004/
- Health Check: http://localhost:4004/health
- OCR Endpoint: http://localhost:4004/ocr (POST)

### Testing the Server

#### 1. Using cURL

Test with an image file:
```bash
# Basic OCR request
curl -X POST -F "file=@test_image.png" http://localhost:4004/ocr

# Save response to file
curl -X POST -F "file=@test_image.png" http://localhost:4004/ocr > result.json

# Pretty print JSON response
curl -X POST -F "file=@test_image.png" http://localhost:4004/ocr | python -m json.tool
```

#### 2. Using Python

```python
import requests
import json

def perform_ocr(image_path, server_url="http://localhost:4004"):
    """Perform OCR on an image file"""
    url = f"{server_url}/ocr"

    with open(image_path, 'rb') as f:
        files = {'file': f}
        response = requests.post(url, files=files)

    if response.status_code == 200:
        result = response.json()

        # Extract full text
        full_text = result.get('full_text', '')
        print(f"Full Text: {full_text}")

        # Get individual text boxes with positions
        for box in result.get('text_boxes', []):
            print(f"Text: {box['text']}")
            print(f"Confidence: {box['confidence']:.2%}")
            print(f"Position: {box['position']}")
            print("-" * 40)

        return result
    else:
        print(f"Error: {response.status_code}")
        return None

# Example usage
result = perform_ocr("test_image.png")
```

#### 3. Using JavaScript/Node.js

```javascript
const FormData = require('form-data');
const fs = require('fs');
const axios = require('axios');

async function performOCR(imagePath) {
    const formData = new FormData();
    formData.append('file', fs.createReadStream(imagePath));

    try {
        const response = await axios.post('http://localhost:4004/ocr', formData, {
            headers: formData.getHeaders()
        });

        console.log('Full Text:', response.data.full_text);
        console.log('Processing Time:', response.data.processing_time, 'seconds');

        // Display each detected text box
        response.data.text_boxes.forEach((box, index) => {
            console.log(`\nText ${index + 1}: ${box.text}`);
            console.log(`Confidence: ${(box.confidence * 100).toFixed(2)}%`);
        });

        return response.data;
    } catch (error) {
        console.error('OCR Error:', error.message);
        return null;
    }
}

// Usage
performOCR('test_image.png');
```

#### 4. Using HTML/Browser

```html
<!DOCTYPE html>
<html>
<head>
    <title>OCR Client</title>
</head>
<body>
    <h1>OCR Image Upload</h1>
    <input type="file" id="fileInput" accept="image/*">
    <button onclick="performOCR()">Perform OCR</button>
    <div id="result"></div>

    <script>
    async function performOCR() {
        const fileInput = document.getElementById('fileInput');
        const resultDiv = document.getElementById('result');

        if (!fileInput.files[0]) {
            alert('Please select an image file');
            return;
        }

        const formData = new FormData();
        formData.append('file', fileInput.files[0]);

        try {
            const response = await fetch('http://localhost:4004/ocr', {
                method: 'POST',
                body: formData
            });

            const result = await response.json();

            if (result.success) {
                resultDiv.innerHTML = `
                    <h2>OCR Result:</h2>
                    <p><strong>Full Text:</strong> ${result.full_text}</p>
                    <p><strong>Processing Time:</strong> ${result.processing_time.toFixed(2)} seconds</p>
                    <h3>Detected Text Boxes:</h3>
                    <ul>
                        ${result.text_boxes.map(box => `
                            <li>
                                <strong>Text:</strong> ${box.text}<br>
                                <strong>Confidence:</strong> ${(box.confidence * 100).toFixed(2)}%
                            </li>
                        `).join('')}
                    </ul>
                `;
            } else {
                resultDiv.innerHTML = `<p>Error: ${result.message}</p>`;
            }
        } catch (error) {
            resultDiv.innerHTML = `<p>Error: ${error.message}</p>`;
        }
    }
    </script>
</body>
</html>
```

## Deployment Options

### Docker

Create a Dockerfile:
```dockerfile
FROM python:3.9-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 4004

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "4004"]
```

Build and run:
```bash
docker build -t paddleocr-server .
docker run -p 4004:4004 paddleocr-server
```

### Systemd Service (Linux)

Create `/etc/systemd/system/ocr-server.service`:
```ini
[Unit]
Description=PaddleOCR v5 FastAPI Server
After=network.target

[Service]
Type=simple
User=www-data
WorkingDirectory=/path/to/ocr_server
Environment="PATH=/path/to/ocr_server/venv/bin"
ExecStart=/path/to/ocr_server/venv/bin/uvicorn main:app --host 0.0.0.0 --port 4004
Restart=always

[Install]
WantedBy=multi-user.target
```

Enable and start:
```bash
sudo systemctl enable ocr-server
sudo systemctl start ocr-server
```

### Windows Service

Use NSSM (Non-Sucking Service Manager):
```bash
nssm install OCRServer "C:\path\to\python.exe" "C:\path\to\main.py"
nssm start OCRServer
```

## Configuration

### Port Configuration
To change the port, modify the last line in `main.py`:
```python
uvicorn.run(app, host="0.0.0.0", port=4004, ...)
```

### Language Support
The server uses the Chinese model (`lang='ch'`) which supports:
- Traditional Chinese (zh-tw)
- Simplified Chinese (zh-cn)
- English (en)

## Performance

- First request initializes the OCR models (may take 5-10 seconds)
- Subsequent requests are faster (~1-3 seconds depending on image size)
- Models are cached after first initialization

## Troubleshooting

### Model Download Issues
If model download fails, you can manually download models from:
- Models are automatically downloaded to `~/.paddlex/official_models/`
- Clear this directory to force re-download

### Memory Issues
- Ensure at least 2GB RAM available
- For production, 4GB+ RAM recommended

### Port Already in Use
If port 4004 is already in use:
```bash
# Find process using port
netstat -an | grep 4004

# Or change port in main.py
```

## License

This project uses PaddleOCR which is licensed under Apache License 2.0.

## Support

For issues or questions:
- PaddleOCR documentation: https://www.paddleocr.ai/
- FastAPI documentation: https://fastapi.tiangolo.com/