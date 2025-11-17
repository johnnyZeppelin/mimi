import os
from PIL import Image
import argparse

def split_and_save_stereo_images(image_dir, output_root, verbose=True):
    """
    Splits stereo images (top=left, bottom=right) and saves in viewport structure
    
    Args:
        image_dir (str): Path to directory containing stereo PNG images
        output_root (str): Root directory for output viewports (will create 'viewports' subfolder)
        verbose (bool): Whether to print progress details
    """
    # Create output directory structure
    viewport_dir = os.path.join(output_root, "viewports")
    os.makedirs(viewport_dir, exist_ok=True)
    
    # Get all PNG images
    image_files = [f for f in os.listdir(image_dir) 
                  if f.lower().endswith('.png') and os.path.isfile(os.path.join(image_dir, f))]
    
    if not image_files:
        raise ValueError(f"No PNG images found in {image_dir}")
    
    if verbose:
        print(f"Found {len(image_files)} images to process")
        print(f"Output will be saved to: {viewport_dir}")
    
    processed = 0
    for img_file in image_files:
        img_path = os.path.join(image_dir, img_file)
        base_name = os.path.splitext(img_file)[0]
        
        try:
            with Image.open(img_path) as img:
                # Verify image is proper stereo format (height should be even)
                width, height = img.size
                if height % 2 != 0:
                    print(f"⚠️  Skipping {img_file}: height ({height}) is not even")
                    continue
                
                # Split into upper (left) and lower (right) halves
                half_height = height // 2
                left_img = img.crop((0, 0, width, half_height))
                right_img = img.crop((0, half_height, width, height))
                
                # Create image-specific output directory
                img_output_dir = os.path.join(viewport_dir, base_name)
                os.makedirs(os.path.join(img_output_dir, "left"), exist_ok=True)
                os.makedirs(os.path.join(img_output_dir, "right"), exist_ok=True)
                
                # Save viewports
                left_img.save(os.path.join(img_output_dir, "left", f"{base_name}_left.png"))
                right_img.save(os.path.join(img_output_dir, "right", f"{base_name}_right.png"))
                
                if verbose:
                    print(f"✅ Processed: {img_file} → {base_name}/ (left: {left_img.size}, right: {right_img.size})")
                processed += 1
                
        except Exception as e:
            print(f"❌ Error processing {img_file}: {str(e)}")
    
    if verbose:
        print(f"\nCompleted processing {processed}/{len(image_files)} images")
        print(f"Viewport structure created at: {viewport_dir}")
    
    return processed

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Split stereo images into left/right viewports')
    parser.add_argument('--image_dir', required=True, 
                        help='Directory containing stereo PNG images (top=left, bottom=right)')
    parser.add_argument('--output_root', required=True,
                        help='Root directory for output (will create /viewports/ subfolder)')
    parser.add_argument('--quiet', action='store_true', 
                        help='Suppress verbose output')
    
    args = parser.parse_args()
    
    split_and_save_stereo_images(
        image_dir=args.image_dir,
        output_root=args.output_root,
        verbose=not args.quiet
    )

