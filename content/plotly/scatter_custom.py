"""A plotly scatter plot with custom colors, marker shapes, and hover tooltips.

    uv run content/plotly/scatter_custom.py

Each dot is a 19th-century novel: when it was published (x) and roughly how
long it is (y). Color AND marker shape both show the genre, so the chart still
works for colorblind readers and when printed in black and white. Hover over
any dot to see the title, author, and exact word count.

The word counts are rounded estimates; they're here for practice, not for
citing.
"""

import pandas as pd
import plotly.express as px

# ---------------------------------------------------------------------------
# 1. The data: one row per novel, typed out by hand.
#    A dict of lists -> each key becomes a column, each list holds that
#    column's values (in the same row order across all lists).
# ---------------------------------------------------------------------------
novels = pd.DataFrame(
    {
        "title": [
            "Pride and Prejudice",
            "Emma",
            "Jane Eyre",
            "Frankenstein",
            "Wuthering Heights",
            "Strange Case of Dr Jekyll and Mr Hyde",
            "Dracula",
            "Twenty Thousand Leagues Under the Seas",
            "The Time Machine",
            "The War of the Worlds",
            "The Moonstone",
            "A Study in Scarlet",
            "The Hound of the Baskervilles",
        ],
        "author": [
            "Jane Austen",
            "Jane Austen",
            "Charlotte Brontë",
            "Mary Shelley",
            "Emily Brontë",
            "Robert Louis Stevenson",
            "Bram Stoker",
            "Jules Verne",
            "H. G. Wells",
            "H. G. Wells",
            "Wilkie Collins",
            "Arthur Conan Doyle",
            "Arthur Conan Doyle",
        ],
        "year": [1813, 1815, 1847, 1818, 1847, 1886, 1897, 1870, 1895, 1898, 1868, 1887, 1902],
        "words": [
            122_000,
            160_000,
            183_000,
            75_000,
            107_000,
            25_000,
            160_000,
            140_000,
            32_000,
            60_000,
            196_000,
            43_000,
            59_000,
        ],
        "genre": [
            "Romance",
            "Romance",
            "Romance",
            "Gothic",
            "Gothic",
            "Gothic",
            "Gothic",
            "Science fiction",
            "Science fiction",
            "Science fiction",
            "Mystery",
            "Mystery",
            "Mystery",
        ],
    }
)
print(novels)

# ---------------------------------------------------------------------------
# 2. Custom colors and marker shapes.
#    A dict that maps each genre to exactly what we want means the colors
#    never depend on the order the rows happen to be in.
#    Marker names: https://plotly.com/python/marker-style/
# ---------------------------------------------------------------------------
genre_colors = {
    "Romance": "#2a78d6",  # blue
    "Gothic": "#eb6834",  # orange
    "Science fiction": "#1baf7a",  # green-teal
    "Mystery": "#eda100",  # yellow
}
genre_symbols = {
    "Romance": "circle",
    "Gothic": "square",
    "Science fiction": "diamond",
    "Mystery": "triangle-up",
}

# ---------------------------------------------------------------------------
# 3. Build the scatter plot.
# ---------------------------------------------------------------------------
fig = px.scatter(
    novels,
    x="year",
    y="words",
    color="genre",  # which column decides the color...
    color_discrete_map=genre_colors,  # ...and which color each value gets
    symbol="genre",  # which column decides the marker shape...
    symbol_map=genre_symbols,  # ...and which shape each value gets
    # --- Tooltip (what you see when you hover over a dot) ---
    hover_name="title",  # shown in bold at the top of the tooltip
    hover_data={
        "author": True,  # add a column that isn't on the plot
        "year": True,  # keep the x value
        "words": ":,",  # keep the y value, formatted with commas: 122,000
        "genre": False,  # hide it -- the color/shape already says it
    },
    labels={  # nicer names for axes, legend, and tooltip
        "year": "Year published",
        "words": "Length (words)",
        "genre": "Genre",
        "author": "Author",
    },
    title="How long were 19th-century novels?",
    template="plotly_white",  # clean white background, light grid
)

# Make every marker bigger and give it a thin white outline, so overlapping
# dots (like Jane Eyre and Wuthering Heights, both 1847) stay distinguishable.
fig.update_traces(marker={"size": 14, "line": {"width": 2, "color": "white"}})

# Start the y axis at zero (so a dot twice as high really is twice as long),
# and put commas in the tick labels.
fig.update_yaxes(rangemode="tozero", tickformat=",")

# ---------------------------------------------------------------------------
# 4. Show it.
#    fig.show() opens the chart in your browser (or inline in a notebook).
#    fig.write_html() saves a standalone file you can open or share later.
# ---------------------------------------------------------------------------
fig.write_html("novels_scatter.html")
fig.show()
