import pandas as pd
import pdfplumber


def extract_tables_from_pdf(
    pdf_path: str,
    start_page: int,
    end_page: int
):
    """
    Extract table rows from a range of PDF pages.
    """
    all_rows = []

    with pdfplumber.open(pdf_path) as pdf:
        for page_num in range(start_page, end_page + 1):
            page = pdf.pages[page_num - 1]
            table = page.extract_table()

            if table:
                all_rows.extend(table)

    return all_rows


def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean text fields in DataFrame.
    """
    return df.applymap(
        lambda x: x.replace("\n", " ").strip() if isinstance(x, str) else x
    )


def main():
    pdf_path = "./sample_data/input.pdf"

    # configurable page range
    start_page = 1
    end_page = 3

    # generic headers
    headers = ["Category", "Description", "Details"]

    rows = extract_tables_from_pdf(pdf_path, start_page, end_page)

    df = pd.DataFrame(rows, columns=headers)

    # remove duplicated header rows
    df = df[df[headers[0]] != headers[0]]

    df = clean_dataframe(df)

    output_path = "processed_output.json"
    df.to_json(output_path, orient="records", indent=2, force_ascii=False)

    print(f"JSON file saved to {output_path}")


if __name__ == "__main__":
    main()