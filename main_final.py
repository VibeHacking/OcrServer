from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Dict, Any, Optional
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
    title="PaddleOCR v5 Mobile Server",
    description="OCR API server using PaddleOCR v5 mobile model for text recognition. Supports Traditional Chinese (zh-tw) and English.",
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
    """Initialize and return PaddleOCR instance with v5 mobile model"""
    global ocr_instance, ocr_loading, ocr_error

    if ocr_error:
        raise Exception(f"OCR initialization failed previously: {ocr_error}")

    if ocr_instance is None and not ocr_loading:
        ocr_loading = True
        logger.info("Starting to initialize PaddleOCR v5 mobile model...")
        try:
            from paddleocr import PaddleOCR

            # Initialize with support for Traditional Chinese and English
            # PP-OCRv5 supports multiple languages
            ocr_instance = PaddleOCR(lang='ch')  # 'ch' supports both Simplified and Traditional Chinese plus English
            logger.info("PaddleOCR v5 mobile model initialized successfully")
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
        "service": "PaddleOCR v5 Mobile Server",
        "version": "1.0.0",
        "endpoints": {
            "/": "API information",
            "/health": "Health check",
            "/ocr": "OCR endpoint (POST with image file)",
        },
        "model": "PP-OCRv5",
        "languages": ["Traditional Chinese (zh-tw)", "Simplified Chinese (zh-cn)", "English (en)"],
        "port": 4004,
        "status": "Server is running. OCR will initialize on first use."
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
                "error": ocr_error,
                "message": "OCR initialization failed"
            }
        )

    return {
        "status": "healthy",
        "service": "PaddleOCR v5 Mobile Server",
        "model_loaded": ocr_instance is not None,
        "message": "OCR not yet initialized" if ocr_instance is None else "OCR ready"
    }

@app.post("/ocr")
async def perform_ocr(
    file: UploadFile = File(..., description="Image file to perform OCR on")
):
    """
    Perform OCR on uploaded image using PaddleOCR v5 model
    """
    start_time = time.time()

    # Validate file extension
    allowed_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}
    file_ext = os.path.splitext(file.filename)[1].lower()

    if file_ext not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file format. Allowed formats: {', '.join(allowed_extensions)}"
        )

    try:
        # Read image bytes
        image_bytes = await file.read()

        if len(image_bytes) == 0:
            raise HTTPException(status_code=400, detail="Empty file uploaded")

        # Process image
        logger.info(f"Processing image: {file.filename}")
        image = Image.open(io.BytesIO(image_bytes))
        if image.mode != 'RGB':
            image = image.convert('RGB')
        img_array = np.array(image)

        # Get OCR instance (this will initialize on first call)
        logger.info("Getting OCR instance...")
        ocr = get_ocr_instance()

        # Perform OCR
        logger.info("Performing OCR...")

        # Try the new API first (predict), fall back to old API (ocr) if needed
        try:
            # For newer versions, use predict method
            if hasattr(ocr, 'predict'):
                ocr_results = ocr.predict(img_array)
            else:
                ocr_results = ocr.ocr(img_array)
        except AttributeError:
            # If predict doesn't exist, use ocr
            ocr_results = ocr.ocr(img_array)

        # Format results
        text_boxes = []
        full_text_lines = []

        # Handle different result formats
        if ocr_results:
            # Check if it's the old format (list of results)
            if isinstance(ocr_results, list) and len(ocr_results) > 0:
                # Old format: results for single image
                result_data = ocr_results[0] if ocr_results[0] is not None else []

                for line_result in result_data:
                    if line_result is None:
                        continue

                    # Extract bbox and text info
                    if len(line_result) >= 2:
                        bbox = line_result[0]
                        text_info = line_result[1]

                        # Handle different text_info formats
                        if text_info is not None:
                            if isinstance(text_info, tuple) and len(text_info) >= 2:
                                text = str(text_info[0])
                                confidence = float(text_info[1])
                            elif isinstance(text_info, str):
                                # Sometimes it returns just the text
                                text = text_info
                                confidence = 1.0
                            else:
                                continue

                            # Convert bbox to integer coordinates
                            position = [[int(point[0]), int(point[1])] for point in bbox]

                            text_boxes.append(TextBox(
                                text=text,
                                confidence=confidence,
                                position=position
                            ))
                            full_text_lines.append(text)

            elif hasattr(ocr_results, 'boxes') and hasattr(ocr_results, 'texts'):
                # New format: object with attributes
                for i in range(len(ocr_results.texts)):
                    text = ocr_results.texts[i]
                    confidence = ocr_results.scores[i] if hasattr(ocr_results, 'scores') else 1.0
                    bbox = ocr_results.boxes[i]

                    position = [[int(point[0]), int(point[1])] for point in bbox]

                    text_boxes.append(TextBox(
                        text=text,
                        confidence=float(confidence),
                        position=position
                    ))
                    full_text_lines.append(text)

        full_text = " ".join(full_text_lines)

        processing_time = time.time() - start_time
        logger.info(f"OCR completed in {processing_time:.2f} seconds")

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
        logger.error(f"OCR processing error: {str(e)}")
        import traceback
        logger.error(traceback.format_exc())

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

    # Run server on port 4004
    print("Starting PaddleOCR v5 Mobile Server on port 4004...")
    print("Server will be available at http://localhost:4004")
    print("OCR model will be initialized on first request...")
    print("Supports: Traditional Chinese (zh-tw), Simplified Chinese (zh-cn), and English")

    uvicorn.run(
        app,
        host="0.0.0.0",
        port=4004,
        reload=False,
        log_level="info"
    )