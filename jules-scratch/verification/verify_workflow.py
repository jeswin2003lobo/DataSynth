import os
from playwright.sync_api import Page, expect

def verify_full_workflow(page: Page):
    """
    This test verifies the entire user workflow, from data upload to synthetic data generation.
    """
    # 1. Arrange: Go to the application's home page.
    page.goto("http://localhost:8501")

    # 2. Act: Upload the dataset.
    file_path = os.path.abspath("jules-scratch/verification/sample_data.csv")
    page.set_input_files('input[type="file"]', file_path)

    # 3. Assert: Wait for the initial success message to appear, then disappear.
    # This confirms the upload was processed and the st.rerun() has started.
    success_message = page.locator(".stSuccess")
    expect(success_message).to_be_visible(timeout=15000)
    expect(success_message).to_be_hidden(timeout=15000)

    # 4. Assert: Now that the rerun is complete, check for the updated session status.
    sidebar = page.locator('[data-testid="stSidebar"]')
    expect(sidebar).to_contain_text("Dataset loaded: 4 rows, 3 cols", timeout=15000)

    # 5. Act: Navigate to the Data Preprocessing page.
    page.get_by_role("link", name="Data Preprocessing").click()

    # 6. Act: Remove the 'city' column.
    multiselect = page.locator(".stMultiSelect")
    expect(multiselect).to_be_visible(timeout=10000)
    multiselect.click()
    page.get_by_text("city").click()
    page.get_by_role("button", name="Remove Selected").click()

    # 7. Assert: Verify the 'city' column is gone from the working dataset view.
    expect(page.locator(".stDataFrame").first).not_to_contain_text("city", timeout=10000)

    # 8. Act: Navigate to the Data Exploration page.
    page.get_by_role("link", name="Data Exploration").click()

    # 9. Assert: Verify that the 'city' column is no longer present in the dataframe.
    expect(page.locator(".stDataFrame").first).not_to_contain_text("city")

    # 10. Act: Navigate to the Synthetic Data Generation page.
    page.get_by_role("link", name="Synthetic Data Generation").click()

    # 11. Act: Generate the synthetic dataset.
    page.get_by_role("button", name="Generate Synthetic Data").click()

    # 12. Assert: Wait for the synthetic data preview to appear.
    expect(page.locator("h3", has_text="Synthetic Data Preview")).to_be_visible(timeout=60000)
    expect(page.locator(".stDataFrame").last).to_be_visible()

    # 13. Screenshot: Capture the final result for visual verification.
    page.screenshot(path="jules-scratch/verification/full_workflow_verification.png")

if __name__ == "__main__":
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page()
        verify_full_workflow(page)
        browser.close()