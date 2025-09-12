#!/bin/bash

# Script to restore missing comments from main branch
set -e

echo "=== Restoring Missing Comments from main ==="

# Function to restore comments for a specific file
restore_comments_for_file() {
    local file="$1"
    echo "Processing $file..."
    
    # Get the diff and extract only the removed comment lines
    local removed_comments=$(git diff main main-plus-rag-tests-modules -- "$file" | grep "^-.*#" | sed 's/^-//')
    
    if [ -n "$removed_comments" ]; then
        echo "Found removed comments in $file:"
        echo "$removed_comments"
        
        # Use git restore to get the main version, then selectively apply
        git restore -s main -- "$file"
        
        # Show what was restored
        git diff --cached "$file" | head -20
    else
        echo "No removed comments found in $file"
    fi
}

# Files that have missing comments based on our analysis
files_with_missing_comments=(
    "fairlib/core/types.py"
    "fairlib/core/prompts.py" 
    "fairlib/utils/autograder_utils.py"
    "fairlib/utils/rag_prompts.py"
)

# Process each file
for file in "${files_with_missing_comments[@]}"; do
    if [ -f "$file" ]; then
        restore_comments_for_file "$file"
    else
        echo "File $file not found, skipping..."
    fi
done

echo ""
echo "=== Summary ==="
echo "Review the changes above. If they look correct, run:"
echo "  git add -A"
echo "  git commit -m 'Restore missing comments from main branch'"
echo "  git push -u origin HEAD"
