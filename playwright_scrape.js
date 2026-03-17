// This script extracts all image URLs from a Radiopaedia case page
// Run it via Playwright evaluate on each case page

const cases = [
    "normal-pressure-hydrocephalus",
    "normal-pressure-hydrocephalus-1",
    "normal-pressure-hydrocephalus-2",
    "normal-pressure-hydrocephalus-8",
    "normal-pressure-hydrocephalus-9",
    "normal-pressure-hydrocephalus-12",
    "normal-pressure-hydrocephalus-13",
    "normal-pressure-hydrocephalus-23",
    "normal-pressure-hydrocephalus-36",
];

// For each case, we need to:
// 1. Navigate to the page
// 2. Wait for images to load
// 3. Extract all prod-images-static URLs from img elements
