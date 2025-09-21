from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional
from paddleocr import PaddleOCR
import numpy as np
from PIL import Image
import io
import os
import time
import logging

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="PaddleOCR v5 Server",
    description="OCR API server using PaddleOCR v5. Supports Traditional Chinese (zh-tw) and English.",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Response models
class TextBox(BaseModel):
    text: str
    confidence: float
    position: List[List[int]]

class OCRResult(BaseModel):
    success: bool
    message: str
    text_boxes: Optional[List[TextBox]] = None
    full_text: Optional[str] = None
    processing_time: Optional[float] = None

# Global OCR instance
ocr_instance = None
ocr_loading = False
ocr_error = None

def get_ocr_instance():
    """Initialize and return PaddleOCR instance"""
    global ocr_instance, ocr_loading, ocr_error

    if ocr_error:
        raise Exception(f"OCR initialization failed: {ocr_error}")

    if ocr_instance is None and not ocr_loading:
        ocr_loading = True
        logger.info("Initializing PaddleOCR...")
        try:
            # Initialize with Chinese support (includes Traditional Chinese and English)
            ocr_instance = PaddleOCR(lang='ch')
            logger.info("PaddleOCR initialized successfully")
            ocr_loading = False
        except Exception as e:
            logger.error(f"Failed to initialize PaddleOCR: {str(e)}")
            ocr_loading = False
            ocr_error = str(e)
            raise

    # Wait if still loading
    while ocr_loading:
        time.sleep(0.1)

    return ocr_instance

@app.get("/")
async def root():
    """Root endpoint with API information"""
    return {
        "service": "PaddleOCR v5 Server",
        "version": "1.0.0",
        "endpoints": {
            "/": "API information",
            "/health": "Health check",
            "/ocr": "OCR endpoint (POST with image file)",
        },
        "model": "PP-OCRv5",
        "languages": ["Traditional Chinese (zh-tw)", "Simplified Chinese (zh-cn)", "English (en)"],
        "port": 4004,
        "status": "Server running. OCR initializes on first use."
    }

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    global ocr_instance, ocr_error

    if ocr_error:
        return JSONResponse(
            status_code=503,
            content={
                "status": "unhealthy",
                "error": ocr_error
            }
        )

    return {
        "status": "healthy",
        "service": "PaddleOCR v5 Server",
        "model_loaded": ocr_instance is not None
    }

@app.post("/ocr")
async def perform_ocr(
    file: UploadFile = File(..., description="Image file to perform OCR on")
):
    """
    Perform OCR on uploaded image
    Supports jpg, jpeg, png, bmp, tiff, webp formats
    """
    start_time = time.time()

    # Validate file extension
    allowed_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}
    file_ext = os.path.splitext(file.filename)[1].lower()

    if file_ext not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file format. Allowed: {', '.join(allowed_extensions)}"
        )

    try:
        # Read and process image
        image_bytes = await file.read()
        if len(image_bytes) == 0:
            raise HTTPException(status_code=400, detail="Empty file")

        logger.info(f"Processing: {file.filename}")
        image = Image.open(io.BytesIO(image_bytes))
        if image.mode != 'RGB':
            image = image.convert('RGB')
        img_array = np.array(image)

        # Get OCR instance
        ocr = get_ocr_instance()

        # Perform OCR
        logger.info("Running OCR...")
        ocr_results = ocr.ocr(img_array)

        # Parse results
        text_boxes = []
        full_text_lines = []

        if ocr_results and len(ocr_results) > 0:
            result = ocr_results[0]

            # Handle new PaddleX OCR result format
            if hasattr(result, 'rec_texts') and hasattr(result, 'rec_scores'):
                # New format with rec_texts and rec_scores attributes
                texts = result.rec_texts if hasattr(result, 'rec_texts') else []
                scores = result.rec_scores if hasattr(result, 'rec_scores') else []
                polys = result.rec_polys if hasattr(result, 'rec_polys') else []

                for i in range(len(texts)):
                    text = texts[i]
                    score = float(scores[i]) if i < len(scores) else 1.0

                    # Get bounding box
                    if i < len(polys):
                        poly = polys[i]
                        # Convert to list of [x, y] coordinates
                        position = [[int(pt[0]), int(pt[1])] for pt in poly]
                    else:
                        # Default position if not available
                        position = [[0, 0], [100, 0], [100, 20], [0, 20]]

                    text_boxes.append(TextBox(
                        text=text,
                        confidence=score,
                        position=position
                    ))
                    full_text_lines.append(text)

            # Also try to access as dictionary (backward compatibility)
            elif isinstance(result, dict):
                if 'rec_texts' in result and 'rec_scores' in result:
                    texts = result['rec_texts']
                    scores = result['rec_scores']
                    polys = result.get('rec_polys', [])

                    for i in range(len(texts)):
                        text = texts[i]
                        score = float(scores[i]) if i < len(scores) else 1.0

                        if i < len(polys):
                            poly = polys[i]
                            position = [[int(pt[0]), int(pt[1])] for pt in poly]
                        else:
                            position = [[0, 0], [100, 0], [100, 20], [0, 20]]

                        text_boxes.append(TextBox(
                            text=text,
                            confidence=score,
                            position=position
                        ))
                        full_text_lines.append(text)

        full_text = " ".join(full_text_lines)
        processing_time = time.time() - start_time

        logger.info(f"OCR completed in {processing_time:.2f}s")

        return OCRResult(
            success=True,
            message="OCR completed successfully",
            text_boxes=text_boxes,
            full_text=full_text,
            processing_time=processing_time
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"OCR error: {str(e)}")
        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "message": "OCR processing failed",
                "error": str(e)
            }
        )
    finally:
        await file.close()

if __name__ == "__main__":
    import uvicorn

    print("=" * 50)
    print("PaddleOCR v5 Server")
    print("=" * 50)
    print("Starting server on port 4004...")
    print("API available at: http://localhost:4004")
    print("Supported languages: zh-tw, zh-cn, en")
    print("=" * 50)

    uvicorn.run(
        app,
        host="0.0.0.0",
        port=4004,
        reload=False,
        log_level="info"
    )