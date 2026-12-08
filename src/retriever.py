"""
Step 4: given a question, find the most relevant text chunks, and the images
that sit on the same pages as those chunks.

Images are not searched directly. A chart usually illustrates the text around
it, so if a page's text answers the question, that page's images are shown too.
"""

from dataclasses import dataclass

from src import vectorstore
from src.config import MAX_IMAGES_SHOWN, TOP_K
from src.embeddings import embed_query


@dataclass
class Retrieved:
    hits: list      # the best text chunks, best first
    images: list    # images from the pages those chunks came from


def retrieve(question: str) -> Retrieved:
    query_vector = embed_query(question)
    hits = vectorstore.search(query_vector, TOP_K)
    images = vectorstore.images_for_hits(hits, MAX_IMAGES_SHOWN)
    return Retrieved(hits=hits, images=images)
