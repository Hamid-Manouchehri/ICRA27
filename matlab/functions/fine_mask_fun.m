function fine_mask = fine_mask_fun(x_m, y_m, shape_index)
%FINE_MASK_FUN True where the TCP is in the fine area of the shape.
%
% Geometric rule on the CoppeliaSim position [m], per shape:
%   fine_gross (1): x > 0.06, or the upper-left and lower-left corners
%                   (x < -0.063 and (y > -0.592 or y < -0.715), the last
%                   3 cm of path on each side of the corner)
%   pear (2): x > 0.06
%   ellipse (3): x > 0.08 or x < -0.11
%
% Inputs:
%   x_m: [n x 1] TCP x position, CoppeliaSim frame [m]
%   y_m: [n x 1] TCP y position, CoppeliaSim frame [m]
%   shape_index: shape code (fine_gross: 1, pear: 2, ellipse: 3)
%
% Outputs:
%   fine_mask: [n x 1] logical, true inside the fine area

if shape_index == 3
    fine_mask = x_m > 0.08 | x_m < -0.11;
elseif shape_index == 1
    fine_mask = x_m > 0.06 | (x_m < -0.063 & (y_m > -0.592 | y_m < -0.715));
else
    fine_mask = x_m > 0.06;
end
end
