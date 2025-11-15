import os
import glob
import cv2
import numpy as np
import matplotlib.pyplot as plt

def imread(img_path):
    """Read image and convert BGR to RGB"""
    img = cv2.imread(img_path)
    if img is None:
        print(f"Warning: Could not read {img_path}")
        return None
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img

def adjust_brightness(img, factor=2.0):
    """Adjust image brightness for better visibility"""
    img_adjusted = np.clip(img * factor, 0, 255).astype(np.uint8)
    return img_adjusted

def visualize_sr_results(input_folder, output_folder, save_folder):
    """Visualize low-resolution and super-resolved images side by side"""
    
    # Create save folder
    os.makedirs(save_folder, exist_ok=True)
    
    # Get all output images
    output_list = sorted(glob.glob(os.path.join(output_folder, '*_test_single_image.png')))
    
    if not output_list:
        print(f"No output images found in {output_folder}")
        return
    
    print(f"Found {len(output_list)} output images to visualize")
    
    for output_path in output_list:
        basename = os.path.basename(output_path)
        original_name = basename.replace('_test_single_image.png', '')
        
        # Find corresponding input image
        input_path = None
        for ext in ['.png', '.jpg', '.jpeg', '.bmp', '.tiff']:
            possible_input = os.path.join(input_folder, original_name + ext)
            if os.path.exists(possible_input):
                input_path = possible_input
                break
        
        if input_path is None:
            print(f"No input found for output: {basename}")
            continue
        
        # Read images
        img_input = imread(input_path)
        img_output = imread(output_path)
        
        if img_input is None or img_output is None:
            continue
        
        # Adjust brightness for dark images
        img_input_bright = adjust_brightness(img_input, factor=2.5)
        img_output_bright = adjust_brightness(img_output, factor=2.5)
        
        # Create comparison with original brightness
        fig = plt.figure(figsize=(16, 14))
        
        # Row 1: Original brightness
        ax1 = fig.add_subplot(2, 2, 1)
        plt.title(f'LR - Original\n{img_input.shape[1]}x{img_input.shape[0]}', fontsize=16)
        ax1.axis('off')
        ax1.imshow(img_input)
        
        ax2 = fig.add_subplot(2, 2, 2)
        plt.title(f'SR - Original (4x)\n{img_output.shape[1]}x{img_output.shape[0]}', fontsize=16)
        ax2.axis('off')
        ax2.imshow(img_output)
        
        # Row 2: Enhanced brightness
        ax3 = fig.add_subplot(2, 2, 3)
        plt.title(f'LR - Enhanced (2.5x brightness)', fontsize=16)
        ax3.axis('off')
        ax3.imshow(img_input_bright)
        
        ax4 = fig.add_subplot(2, 2, 4)
        plt.title(f'SR - Enhanced (2.5x brightness)', fontsize=16)
        ax4.axis('off')
        ax4.imshow(img_output_bright)
        
        plt.tight_layout()
        
        # Save comparison
        save_path = os.path.join(save_folder, f"{original_name}_comparison.png")
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        # Create zoomed-in crop comparison (center crop)
        h_in, w_in = img_input.shape[:2]
        h_out, w_out = img_output.shape[:2]
        
        # Crop center region (1/4 of the image)
        crop_h_in = h_in // 4
        crop_w_in = w_in // 4
        crop_h_out = h_out // 4
        crop_w_out = w_out // 4
        
        center_y_in, center_x_in = h_in // 2, w_in // 2
        center_y_out, center_x_out = h_out // 2, w_out // 2
        
        crop_input = img_input[
            center_y_in - crop_h_in:center_y_in + crop_h_in,
            center_x_in - crop_w_in:center_x_in + crop_w_in
        ]
        crop_output = img_output[
            center_y_out - crop_h_out:center_y_out + crop_h_out,
            center_x_out - crop_w_out:center_x_out + crop_w_out
        ]
        
        # Resize input crop to match output size for fair comparison
        crop_input_resized = cv2.resize(crop_input, (crop_output.shape[1], crop_output.shape[0]), 
                                        interpolation=cv2.INTER_CUBIC)
        
        # Enhance brightness for crops
        crop_input_bright = adjust_brightness(crop_input_resized, factor=2.5)
        crop_output_bright = adjust_brightness(crop_output, factor=2.5)
        
        # Create crop comparison
        fig2 = plt.figure(figsize=(16, 8))
        
        ax1 = fig2.add_subplot(1, 2, 1)
        plt.title(f'LR (Bicubic upscaled) - Center Crop', fontsize=18)
        ax1.axis('off')
        ax1.imshow(crop_input_bright)
        
        ax2 = fig2.add_subplot(1, 2, 2)
        plt.title(f'SR (MambaIR) - Center Crop', fontsize=18)
        ax2.axis('off')
        ax2.imshow(crop_output_bright)
        
        plt.tight_layout()
        
        crop_save_path = os.path.join(save_folder, f"{original_name}_crop_comparison.png")
        plt.savefig(crop_save_path, dpi=200, bbox_inches='tight')
        plt.close()
        
        print(f"\n✓ Processed: {original_name}")
        print(f"  Input: {os.path.basename(input_path)} - Size: {img_input.shape}")
        print(f"  Output: {basename} - Size: {img_output.shape}")
        print(f"  Saved full comparison: {save_path}")
        print(f"  Saved crop comparison: {crop_save_path}")
        print("-" * 70)

if __name__ == "__main__":
    input_folder = "/workspace/samples/inputs"
    output_folder = "/workspace/results/test_single_image/visualization/MyImages"
    save_folder = "/workspace/results/test_single_image/comparisons"
    
    print(f"Input folder: {input_folder}")
    print(f"Output folder: {output_folder}")
    print(f"Comparisons will be saved to: {save_folder}")
    print("=" * 70)
    
    visualize_sr_results(input_folder, output_folder, save_folder)
    
    print("\n✓ All comparisons saved!")
    print(f"View them in: {save_folder}")
    print("\nTip: Look at the *_crop_comparison.png files for detailed differences!")