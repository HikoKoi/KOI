import asyncio
import logging
import random
import httpx
from app.config import settings

logger = logging.getLogger(__name__)

VOYAGE_API_URL = "https://api.voyageai.com/v1/embeddings"
EMBEDDING_DIMENSIONS = 1024
MAX_BATCH_SIZE = 128  # Voyage AI maximum allowed items per request

# Global semaphore to serialize requests to Voyage AI and prevent concurrent rate limits (429)
_voyage_semaphore = asyncio.Semaphore(1)


async def generate_embeddings(texts: list[str], input_type: str = "document") -> list[list[float]]:
    """Generate embeddings for a list of texts using Voyage AI.
    
    Includes auto-batching (max 128 items per call) and exponential backoff retry
    to handle Voyage AI rate limits (429) or transient 5xx server errors.
    """
    if not settings.VOYAGE_API_KEY:
        logger.warning("VOYAGE_API_KEY is not set. Skipping vector embedding generation.")
        return []

    if not texts:
        return []

    sanitized = [t.strip() or " " for t in texts]
    all_embeddings = []
    
    max_retries = 5
    base_delay = 4.0  # seconds

    async with _voyage_semaphore:
        async with httpx.AsyncClient(timeout=30.0) as client:
            # Process in batches of 128 to stay within Voyage limits
            for i in range(0, len(sanitized), MAX_BATCH_SIZE):
                batch = sanitized[i : i + MAX_BATCH_SIZE]
                batch_embeddings = []
                
                for attempt in range(max_retries):
                    try:
                        response = await client.post(
                            VOYAGE_API_URL,
                            headers={
                                "Authorization": f"Bearer {settings.VOYAGE_API_KEY}",
                                "Content-Type": "application/json",
                            },
                            json={
                                "input": batch,
                                "model": settings.VOYAGE_EMBEDDING_MODEL,
                                "input_type": input_type,
                            },
                        )
                        response.raise_for_status()
                        data = response.json()
                        
                        items = data.get("data", [])
                        sorted_items = sorted(items, key=lambda x: x["index"])
                        batch_embeddings = [item["embedding"] for item in sorted_items]
                        
                        # Add a small delay between batches if there are more to process
                        if i + MAX_BATCH_SIZE < len(sanitized):
                            await asyncio.sleep(2.0)
                        break  # Success: exit the retry loop
                        
                    except httpx.HTTPStatusError as e:
                        status_code = e.response.status_code
                        logger.error(f"Voyage AI HTTP error {status_code}: {e.response.text}")
                        if status_code == 429 or status_code >= 500:
                            if attempt == max_retries - 1:
                                logger.error(f"Voyage AI request failed after {max_retries} attempts.")
                                raise
                            
                            # Exponential backoff with jitter to prevent collision
                            delay = base_delay * (2 ** attempt) + random.uniform(0.1, 1.0)
                            logger.warning(f"Voyage AI rate limit/server error ({status_code}). Retrying in {delay:.2f}s...")
                            await asyncio.sleep(delay)
                        else:
                            raise  # 400, 401, 403: fail immediately
                    except (httpx.TimeoutException, httpx.NetworkError) as e:
                        if attempt == max_retries - 1:
                            logger.error("Voyage AI connection issue failed after retries.")
                            raise
                        
                        delay = base_delay * (2 ** attempt) + random.uniform(0.1, 1.0)
                        logger.warning(f"Voyage AI network timeout/issue. Retrying in {delay:.2f}s...")
                        await asyncio.sleep(delay)

                all_embeddings.extend(batch_embeddings)
                
    # Verify dimensions
    for vec in all_embeddings:
        if len(vec) != EMBEDDING_DIMENSIONS:
            raise ValueError(f"Expected {EMBEDDING_DIMENSIONS} dimensions, got {len(vec)}")
            
    return all_embeddings


async def generate_embedding(text: str, input_type: str = "query") -> list[float] | None:
    """Generate embedding for a single text. Returns None if API key is not configured."""
    if not settings.VOYAGE_API_KEY:
        return None
    res = await generate_embeddings([text], input_type=input_type)
    return res[0] if res else None
