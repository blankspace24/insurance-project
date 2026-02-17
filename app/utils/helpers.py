def extract_pages_text(pages, page_numbers):

    return "\n\n".join(
        page["text"]
        for page in pages
        if page["page_no"] in page_numbers
    )
