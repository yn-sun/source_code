import collections
import heapq
import random

from openai import OpenAI

# deepseek
client = OpenAI(api_key="sk-f295a6f115c3484ab9c6e54e1b6d87d7", base_url="https://api.deepseek.com")

response = client.chat.completions.create(
    model="deepseek-reasoner",
    messages=[
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "请用 DeepSeek 模型回复这句话！"},
    ],
    stream=False  # 设置为 True 可启用流式输出
)


print(response.choices[0].message.content)


class Solution:
    def groupAnagrams(self, strs: List[str]) -> List[List[str]]:
        mp = collections.defaultdict(list)
        for st in strs:
            key = "".join(sorted(st))
            mp[key].append(st)
        return list(mp.values)


class Solution:
    def longestConsecutive(self, nums: List[int]) -> int:
        if len(nums) == 1:
            return 1
        sl = sorted(nums)
        length = 0
        for j in range(1, len(nums)):
            if sl[j] == sl[j-1] + 1:
                length += 1
        if length != 0:
            length += 1
        return length

class Solution:
    def longestConsecutive(self, nums: List[int]) -> int:
        longest_streak = 0
        num_set = set(nums)

        for num in num_set:
            if num - 1 not in num_set:
                current_num = num
                current_streak = 1

                while current_num + 1 in num_set:
                    current_num += 1
                    current_streak += 1

                longest_streak = max(longest_streak, current_streak)

        return longest_streak

class Solution:
    def moveZeroes(self, nums: List[int]) -> None:
        """
        Do not return anything, modify nums in-place instead.
        """
        zero_count = nums.count(0)
        nums[:] = [x for x in nums if x != 0] + [0]*zero_count

        slow = 0
        fast = 1
        while fast < len(nums):
            if fast == slow or nums[fast] == 0:
                fast += 1
            elif nums[slow] != 0:
                slow += 1
            else:
                nums[slow] = nums[fast]
                nums[fast] = 0

class Solution:
    def maxArea(self, height: List[int]) -> int:
        result = 0
        left = 0
        right = len(height)-1
        while(left<right):
            l = right - left
            h = min(height[left], height[right])
            area = l*h
            result = max(result,area)
            if height[left] < height[right]:
                left += 1
            else:
                right -= 1
        return result

class Solution:
    def reverseString(self, s: List[str]) -> None:
        left = 0
        right = len(s) - 1
        while(left<right):
            s[left], s[right] = s[right], s[left]
            left += 1
            right -= 1
        return s


class Solution:
    def removeDuplicates(self, nums: List[int]) -> int:
        # 定义两个指针
        slow = 0
        fast = 1
        # 可以视作把非重复元素放在数组左边
        while fast < len(nums):
            if nums[slow] != nums[fast]:
                slow += 1
                nums[slow] = nums[fast]
            fast += 1
        return slow + 1


class Solution:
    def maxArea(self, height: List[int]) -> int:
        left = 0
        right = len(height) - 1
        water = 0
        while left < right:
            l = right- left
            h = max(height[left], height[right])
            area = l * h
            water = max(water, area)
        return water


class Solution:
    def threeSum(self, nums: List[int]) -> List[List[int]]:
        set = []
        if len(nums) < 3:
            return set
        set_nums = sorted(nums)
        for i in range(len(set_nums)):
            if set_nums[i] > 0:
                return set
            if i > 0 and set_nums[i] == set_nums[i - 1]:
                continue
            left = i + 1
            right = len(set_nums) - 1
            while left < right:
                if set_nums[i] + set_nums[left] + set_nums[right] == 0:
                    set.append([set_nums[i], set_nums[left], set_nums[right]])
                    while left < right and set_nums[left] == set_nums[left + 1]:
                        left += 1
                    while left < right and set_nums[right] == set_nums[right - 1]:
                        right -= 1
                    left += 1
                    right += 1

                elif set_nums[i] + set_nums[left] + set_nums[right] > 0:
                    right -= 1
                elif set_nums[i] + set_nums[left] + set_nums[right] < 0:
                    left += 1
        return set


class Solution(object):
	def inorderTraversal(self, root):
		"""
		:type root: TreeNode
		:rtype: List[int]
		"""
		res = []
		def dfs(root):
			if not root:
				return
			# 按照 左-打印-右的方式遍历
			dfs(root.left)
			res.append(root.val)
			dfs(root.right)
		dfs(root)
		return res


class Solution:
    def trap(self, height: List[int]) -> int:
        ans = 0
        left, right = 0, len(height) - 1
        leftMax = rightMax = 0

        while left < right:
            leftMax = max(leftMax, height[left])
            rightMax = max(rightMax, height[right])
            if height[left] < height[right]:
                ans += leftMax - height[left]
                left += 1
            else:
                ans += rightMax-height[right]
                right -= 1
        return ans

class Solution:
    def lengthOfLongestSubstring(self, s: str) -> int:

        dic = {}
        res = 0
        i = -1
        for j in range(len(s)):
            if s[j] in dic:
                i = max(dic[s[j]],i)
            dic[s[j]] = j
            res = max(res,j-1)
        return res


class Solution:
    def lengthOfLongestSubstring(self, s: str) -> int:
        left, right = 0,0
        res = 0
        if len(s) == 0:
            return 0
        if len(set(s)) == len(s):
            return len(s)
        if s.count(s[0])==len(s):
            return 1

        while right<len(s):
            if s[right] not in s[left:right]:
                right += 1
                res = max(res, len(s[left:right]))
            else:
                while s[right] in s[left:right]:
                    left += 1
        return res


# Definition for singly-linked list.
# class ListNode:
#     def __init__(self, x):
#         self.val = x
#         self.next = None

class Solution:
    def getIntersectionNode(self, headA: ListNode, headB: ListNode) -> Optional[ListNode]:
        len_A, len_B = 0, 0
        cur_A = headA
        cur_B = headB

        while cur_A:
            cur_A = cur_A.next
            len_A += 1

        while cur_B:
            cur_B = cur_B.next
            len_B += 1

        cur_A = headA
        cur_B = headB

        if len_A>len_B:
            for i in range(len_A-len_B):
                cur_A = cur_A.next
        elif len_A<len_B:
            for j in range(len_B-len_A):
                cur_B = cur_B.next

        while cur_A != cur_B:
            cur_A = cur_A.next
            cur_B = cur_B.next
        return cur_B


# Definition for singly-linked list.
# class ListNode:
#     def __init__(self, val=0, next=None):
#         self.val = val
#         self.next = next
class Solution:
    def reverseList(self, head: Optional[ListNode]) -> Optional[ListNode]:
        len = 0
        cur = head
        pre = None

        while cur:
             temp = cur.next
             cur.next = pre
             pre = cur
             cur = temp
        return pre




class Solution:
    def findAnagrams(self, s: str, p: str) -> List[int]:
        length = len(p)
        p_count = Counter(p)
        p_set = set(p)
        count = 0
        res = []
        for i in range(len(s)-length+1):
            if Counter(s[i:i + length]) == p_count:
                res.append(i)
        return res


class Solution:
    def subarraySum(self, nums: List[int], k: int) -> int:
        count = 0
        n = len(nums)

        preSums = collections.defaultdict(int)
        preSums[0] = 1

        preSum = 0
        for i in range(n):
            preSum += nums[i]
            count += preSums[preSum-k]
            preSums[preSum] += 1


        return count


class Solution:
    def maxSubArray(self, nums: List[int]) -> int:
        for i in range(1,len(nums)):
            nums[i] += max(nums[i-1],0)
        return max(nums)

class Solution:
    def maxSubArray(self, nums: List[int]) -> int:
        for i in range(1, len(nums)):
            nums[i] += max(nums[i - 1], 0)
        return max(nums)


class Solution:
    def merge(self, intervals: List[List[int]]) -> List[List[int]]:
        intervals = sorted(intervals)
        i = 0
        while i < len(intervals)-1:
            if intervals[i][1] >= intervals[i+1][0] and intervals[i][1] <= intervals[i+1][1]:
                intervals[i][1] = intervals[i+1][1]
                del intervals[i+1]
            elif intervals[i][0] <= intervals[i+1][0] and intervals[i][1] >= intervals[i+1][1]:
                del intervals[i+1]
            else:
                i += 1
        return intervals


class Solution:
    def rotate(self, nums: List[int], k: int) -> None:
        """
        Do not return anything, modify nums in-place instead.
        """
        temp = nums[-k:]
        new_nums = nums[:-k]
        new_nums = temp+new_nums
        for i in range(len(nums)):
            nums[i] = new_nums[i]


class Solution:
    def maxSlidingWindow(self, nums: List[int], k: int) -> List[int]:
        deque = collections.deque()
        res, n = [], len(nums)
        for i, j in zip(range(1-k,n+1-k),range(n)):
            if i > 0 and deque[0] == nums[i-1]:
                deque.popleft()

            while deque and deque[-1] < nums[j]:
                deque.pop()

            deque.append(nums[j])

            if i >= 0:
                res.append(deque[0])

        return res


class Solution:
    def productExceptSelf(self, nums: List[int]) -> List[int]:
        n = len(nums)
        ans = []
        pre = [1] * n
        for i in range(1,n):
            pre[i] = pre[i-1]*nums[i-1]

        suf = [1] * n
        for i in range(n-2,-1,-1):
            suf[i] =suf[i+1] * nums[i+1]

        for (p, s) in zip(pre,suf):
            ans.append(p*s)

        return ans


class Solution:
    def setZeroes(self, matrix: List[List[int]]) -> None:
        """
        Do not return anything, modify matrix in-place instead.
        """
        ans = [row[:] for row in matrix]
        for i in range(len(matrix)):
            for j in range(len(matrix[0])):
                if ans[i][j] == 0:
                    for t in range(len(matrix[0])):
                        matrix[i][t] = 0
                    for p in range(len(matrix)):
                        matrix[p][j] = 0


class Solution:
    def spiralOrder(self, matrix: List[List[int]]) -> List[int]:
        if not matrix:
            return []
        result = []
        top, bottom, left, right = 0, len(matrix)-1, 0, len(matrix[0]) - 1

        while True:
            for i in range(left, right+1):
                result.append(matrix[top][i])
            top += 1
            if top > bottom:
                break

            for i in range(top, bottom+1):
                result.append(matrix[i][right])
            right -= 1
            if left > right:
                break

            for i in range(right, left-1, -1):
                result.append(matrix[bottom][i])
            bottom -= 1
            if top > bottom:
                break

            for i in range(bottom, top-1, -1):
                result.append(matrix[i][left])
            left += 1
            if left > right:
                break

        return result


class Solution:
    def rotate(self, matrix: List[List[int]]) -> None:
        """
        Do not return anything, modify matrix in-place instead.
        """
        for i in range(len(matrix)):
            for j in range(i+1, len(matrix)):
                temp = matrix[i][j]
                matrix[i][j] = matrix[j][i]
                matrix[j][i] = temp

        for i in range(len(matrix[0])//2):
            matrix[:][i], matrix[:][len(matrix[0])-i] = matrix[:][len(matrix[0])-i], matrix[:][i]


class Solution:
    def searchMatrix(self, matrix: List[List[int]], target: int) -> bool:
        for i in range(len(matrix)):
            for j in range(len(matrix[0])):
                if target == matrix[i][j]:
                    return True

        return False


class Solution:
    def searchMatrix(self, matrix: List[List[int]], target: int) -> bool:
        m, n = len(matrix), len(matrix[0])
        i, j = 0, n-1
        while i<m and j >=0:
            if target == matrix[i][j]:
                return True
            elif target > matrix[i][j]:
                i += 1
            elif target < matrix[i][j]:
                j -= 1
        return False



# Definition for singly-linked list.
# class ListNode:
#     def __init__(self, val=0, next=None):
#         self.val = val
#         self.next = next
class Solution:
    def isPalindrome(self, head: Optional[ListNode]) -> bool:
        if (head is None) or (head.next is None):
            return True
        slow = head
        fast = head
        pre = head
        prepre = ListNode(None)

        while (fast and fast.next):
            pre = slow

            slow = slow.next
            fast = fast.next.next

            pre.next = prepre
            prepre = pre

        if (fast):
            slow = slow.next

        while (pre and slow):
            if(pre.val != slow.val):
                return False
            pre = pre.next
            slow = slow.next
        return True


# Definition for singly-linked list.
# class ListNode:
#     def __init__(self, x):
#         self.val = x
#         self.next = None

class Solution:
    def hasCycle(self, head: Optional[ListNode]) -> bool:
        slow = fast = head
        while fast and fast.next:
            slow = slow.next
            fast = fast.next.next
            if fast is slow:
                return True
        return False


# Definition for singly-linked list.
# class ListNode:
#     def __init__(self, x):
#         self.val = x
#         self.next = None

class Solution:
    def detectCycle(self, head: Optional[ListNode]) -> Optional[ListNode]:
        slow = fast = head
        while fast and fast.next:
            slow = slow.next
            fast = fast.next.next
            if fast is slow:
                break
        if not fast or not fast.next:
            return None
        ptr = head
        while slow and ptr != slow:
            ptr = ptr.next
            slow = slow.next
        return slow


# Definition for singly-linked list.
# class ListNode:
#     def __init__(self, val=0, next=None):
#         self.val = val
#         self.next = next
class Solution:
    def mergeTwoLists(self, list1: Optional[ListNode], list2: Optional[ListNode]) -> Optional[ListNode]:
        cur = dum = ListNode(0)
        while list1 and list2:
            if list1.val < list2.val:
                cur.next, list1 = list1, list1.next
            else:
                cur.next, list2 = list2, list2.next

            cur = cur.next
        cur.next = list1 if list1 else list2
        return dum.next


# Definition for singly-linked list.
# class ListNode:
#     def __init__(self, val=0, next=None):
#         self.val = val
#         self.next = next
class Solution:
    def addTwoNumbers(self, l1: Optional[ListNode], l2: Optional[ListNode]) -> Optional[ListNode]:
        result = ListNode(0)
        r = result
        carry = 0

        while(l1 or l2):
            x = (l1.val if l1 else 0)
            y = (l2.val if l2 else 0)
            s = carry + x + y

            carry = s // 10
            r.next = ListNode(s%10)
            r = r.next

            if l1 != None:
                l1 = l1.next
            if l2 != None:
                l2 = l2.next

        if carry > 0:
            r.next = ListNode(1)

        return result.next


# Definition for singly-linked list.
# class ListNode:
#     def __init__(self, val=0, next=None):
#         self.val = val
#         self.next = next
class Solution:
    def removeNthFromEnd(self, head: Optional[ListNode], n: int) -> Optional[ListNode]:
        dummy = ListNode(0, head)
        cur = head
        length = 0
        while cur:
            length += 1
            cur = cur.next

        cur2 = dummy
        temp = 0
        for _ in range(length-n):
            cur2 = cur2.next

        cur2.next = cur2.next.next
        return dummy.next


# Definition for singly-linked list.
# class ListNode:
#     def __init__(self, val=0, next=None):
#         self.val = val
#         self.next = next
class Solution:
    def swapPairs(self, head: Optional[ListNode]) -> Optional[ListNode]:
        node0 = dummy = ListNode(next=head)
        node1 = head
        while node1 and node1.next:
            node2 = node1.next
            node3 = node2.next

            node0.next = node2
            node2.next = node1
            node1.next = node3

            node0 = node1
            node1 = node3

        return dummy.next


"""
# Definition for a Node.
class Node:
    def __init__(self, x: int, next: 'Node' = None, random: 'Node' = None):
        self.val = int(x)
        self.next = next
        self.random = random
"""


class Solution:
    def copyRandomList(self, head: 'Optional[Node]') -> 'Optional[Node]':
        if head is None:
            return None

        cur = head
        while cur:
            cur.next = Node(cur.val, cur.next)
            cur = cur.next.nxt

        cur = head
        while cur:
            if cur.random:
                cur.next.random = cur.random.next
            cur = cur.next.next

        cur = head.next
        while cur.next:
            cur.next = cur.next.next
            cur = cur.next

        return head.next


# Definition for a binary tree node.
# class TreeNode:
#     def __init__(self, val=0, left=None, right=None):
#         self.val = val
#         self.left = left
#         self.right = right
class Solution:
    def maxDepth(self, root: Optional[TreeNode]) -> int:
        ans = 0
        def dfs(node: Optional[TreeNode], depth: int) -> int:
            if node is None:
                return
            depth += 1
            nonlocal ans
            ans = max(ans, depth)
            dfs(node.left, depth)
            dfs(node.right, depth)
        dfs(root,0)
        return ans


# Definition for a binary tree node.
# class TreeNode:
#     def __init__(self, val=0, left=None, right=None):
#         self.val = val
#         self.left = left
#         self.right = right
class Solution:
    def invertTree(self, root: Optional[TreeNode]) -> Optional[TreeNode]:
        if root is None:
            return None
        def dfs(node: Optional[TreeNode]) -> Optional[TreeNode]:
            if node is None:
                return
            node.left, node.right = node.right, node.left
            dfs(node.left)
            dfs(node.right)
            return node
        res = dfs(root)
        return res

# root left right

# Definition for a binary tree node.
# class TreeNode:
#     def __init__(self, val=0, left=None, right=None):
#         self.val = val
#         self.left = left
#         self.right = right
class Solution:
    def isSymmetric(self, root: Optional[TreeNode]) -> bool:
        truth = 0
        def ismirror(t1: Optional[TreeNode], t2: Optional[TreeNode]) -> bool:
            if not t1 and not t2:
                return True
            if not t1 or not t2:
                return False
            return (t1.val == t2.val) and ismirror(t1.left, t2.right) and ismirror(t1,right, t2.left)




        return ismirror(root,root)


# Definition for a binary tree node.
# class TreeNode:
#     def __init__(self, val=0, left=None, right=None):
#         self.val = val
#         self.left = left
#         self.right = right
class Solution:
    def diameterOfBinaryTree(self, root: Optional[TreeNode]) -> int:
        ans = 0
        def dfs(node: Optional[TreeNode]) -> int:
            if node is None:
                return -1
            l_len = dfs(node.left) + 1
            r_len = dfs(node.right) + 1
            nonlocal ans
            ans = max(ans, r_len + l_len)
            return max(l_len, r_len)
        dfs(root)
        return ans


class Solution:
    def isPalindrome(self, s: str) -> bool:
        i, j = 0, len(s) - 1
        while i < j:
            if not s[i].isalnum():
                i += 1
            elif not s[j].isalnum():
                j -= 1
            elif s[i].lower() == s[j].lower():
                i += 1
                j -= 1
            else:
                return False
        return True


class Solution:
    def numIslands(self, grid: List[List[str]]) -> int:
        m = len(grid)
        n = len(grid[0])
        ans = 0

        def dfs(i:int, j:int)->None:
            if i < 0 or i >= m or j < 0 or j >= n or grid[i][j] != 1:
                return
            grid[i][j] == '2'
            dfs(i-1,j)
            dfs(i+1,j)
            dfs(i,j-1)
            dfs(i,j+1)

        for i, row in enumerate(grid):
            for j, line in enumerate(row):
                if line == '1':
                    dfs(i,j)
                    ans += 1
        return ans



























class Solution:
    def numIslands(self, grid: List[List[str]]) -> int:
        m, n = len(grid), len(grid[0])
        def dfs(i: int, j:int) -> None:
            if i < 0 or i >= m or j < 0 or j >= n or grid[i][j] != 1:
                return
            grid[i][j] = '2'
            dfs(i, j-1)
            dfs(i,j+1)
            dfs(i-1,j)
            dfs(i+1,j)
        ans = 0
        for i, row in enumerate(grid):
            for j, line in enumerate(row):
                if line == '1':
                    dfs(i,j)
                    ans += 1
        return ans

class Solution:
    def orangesRotting(self, grid: List[List[int]]) -> int:
        fresh = 0
        m, n = len(grid),len(grid[0])
        q = []

        for i, row in enumerate(grid):
            for j, x in enumerate(row):
                if x == 1:
                    fresh += 1
                elif x == 2:
                    q.append((i,j))
        ans = 0
        while q and fresh:
            ans += 1
            tmp = q
            q = []
            for x,y in tmp:
                for i, j in (x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1):
                    if 0 <= i < m and 0 <= j < n and grid[i][j] == 1:
                        fresh -= 1
                        grid[i][j] = 2
                        q.append((i, j))
        return -1 if fresh else ans


class Solution:
    def orangesRotting(self, grid: List[List[int]]) -> int:
        m, n = len(grid), len(grid[0])
        fresh = 0
        q = []
        for i, row in enumerate(grid):
            for j, x in enumerate(row):
                if x == 1:
                    fresh += 1
                elif x == 2:
                    q.append((i,j))

        ans = 0
        while q and fresh:
            ans += 1
            tem = q
            q = []
            for x,y in tem:
                for i,j in (x-1,y),(x+1,y),(x,y-1),(x,y+1):
                    if 0 <= i <m and 0 <= j < n and grid[i][j] == 1:
                        fresh -= 1
                        grid[i][j] = 2
                        q.append((i,j))

        return -1 if fresh else ans


class Solution:
    def permute(self, nums: List[int]) -> List[List[int]]:
        n = len(nums)
        ans = []
        path = [0] * n
        on_path = [False] * n
        def dfs(i: int) -> None:
            if i == n:
                ans.append(path.copy())
                return
            for j, on in enumerate(on_path):
                if not on:
                    path[i] = nums[j]
                    on_path[j] = True
                    dfs(i+1)
                    on_path[j] = False
        dfs(0)
        return ans


class Solution:
    def isValid(self, s: str) -> bool:
        if len(s) % 2 != 0:
            return False
        mp =  {')': '(', ']': '[', '}': '{'}
        str = []
        for c in s:
            if c not in mp:
                str.append(c)
            elif not str or str.pop() != mp[c]:
                return False
        return not str


# Definition for singly-linked list.
# class ListNode:
#     def __init__(self, val=0, next=None):
#         self.val = val
#         self.next = next
class Solution:
    def sortList(self, head: Optional[ListNode]) -> Optional[ListNode]:
        cur = head
        tmp_val = []
        length = 0
        while cur:
            tmp_val.append(cur.val)
            cur = cur.next
            length += 1

        val_new = sorted(tmp_val)
        cur = head
        for i in range(length):
            cur.val = val_new[i]
            cur = cur.next

        return head

class Node:
    _slots__ = 'prev', 'next', 'key', 'value'
    def __init__(self, key, val):
        self.key = key
        self.val = val



class LRUCache:

    def __init__(self, capacity: int):
        self.capacity = capacity
        self.dummy = Node()
        self.dummy.prev = self.dummy
        self.dummy.next = self.dummy
        self.key_to_node = dict()

    def get_node(self, key:int) -> Optional[Node]:
        if key not in self.key_to_node:
            return None
        node = self.key_to_node[key]
        self.remove(node)
        self.push_front(node)
        return node



    def get(self, key: int) -> int:
        node = self.get_node(key)
        return node.value if node else -1


    def put(self, key: int, value: int) -> None:
        node = self.get_node(key)
        if node:
            node.value = value
            return
        self.key_to_node[key] = node = Node(key,value)
        self.push_front(node)
        if len(self.key_to_node) > self.capacity:
            back_node = self.dummy.prev
            del self.key_to_node[back_node.key]
            self.remove(back_node)

    def remove(self,x:Node)->None:
        x.prev.next = x.next
        x.next.prev = x.prev

    def push_front(self,x:Node)->None:
        x.prev = self.dummy
        x.next = self.dummy.next
        x.prev.next = x
        x.next.prev = x


# Definition for a binary tree node.
# class TreeNode:
#     def __init__(self, val=0, left=None, right=None):
#         self.val = val
#         self.left = left
#         self.right = right
class Solution:
    def levelOrder(self, root: Optional[TreeNode]) -> List[List[int]]:
        ans = []
        def dfs(root: Optional[TreeNode], depth:int):
            tmp = []
            if root == None:
                return
            if len(ans) <= depth:
                ans.append([])
            ans[depth].append(root.val)
            dfs(root.left,depth+1)
            dfs(root.right,depth+1)

        dfs(root,0)
        return ans

# Definition for a binary tree node.
# class TreeNode:
#     def __init__(self, val=0, left=None, right=None):
#         self.val = val
#         self.left = left
#         self.right = right
class Solution:
    def sortedArrayToBST(self, nums: List[int]) -> Optional[TreeNode]:
        def dfs(left: int,right: int) -> Optional[TreeNode]:
            if left == right:
                return None
            m = (left+right) // 2
            return TreeNode(nums[m], dfs(left,m),dfs(m+1,right))
        return dfs(0,len(nums))

# Definition for a binary tree node.
# class TreeNode:
#     def __init__(self, val=0, left=None, right=None):
#         self.val = val
#         self.left = left
#         self.right = right
class Solution:
    def isValidBST(self, root: Optional[TreeNode]) -> bool:
        def dfs(node:Optional[TreeNode],min_val:float,max_val:float) -> bool:
            if node is None:
                return True
            if not (min_val < node.val < max_val):
                return False
            return dfs(node.left, min_val, node.val) and dfs(node.right, node.val, max_val)
        return dfs(root,float('-inf'),float('inf'))


# Definition for a binary tree node.
# class TreeNode:
#     def __init__(self, val=0, left=None, right=None):
#         self.val = val
#         self.left = left
#         self.right = right
class Solution:
    head = None
    def flatten(self, root: Optional[TreeNode]) -> None:
        """
        Do not return anything, modify root in-place instead.
        """
        if root is None:
            return
        self.flatten(root.right)
        self.flatten(root.left)
        root.left = None
        root.right = self.head
        self.head = root



# Definition for a binary tree node.
# class TreeNode:
#     def __init__(self, val=0, left=None, right=None):
#         self.val = val
#         self.left = left
#         self.right = right
class Solution:
    def buildTree(self, preorder: List[int], inorder: List[int]) -> Optional[TreeNode]:
        if not preorder:
            return None

        left_size = inorder.index(preorder[0])
        left = self.buildTree(preorder[1:1+left_size], inorder[:left_size])
        right = self.buildTree(preorder[1+left_size:], inorder[left_size+1:])

        return TreeNode(preorder[0],left,right)

# Definition for a binary tree node.
# class TreeNode:
#     def __init__(self, val=0, left=None, right=None):
#         self.val = val
#         self.left = left
#         self.right = right



class Solution:
    def pathSum(self, root: Optional[TreeNode], targetSum: int) -> int:
        ans = 0
        cnt = defaultdict(int)
        cnt[0] = 1

        def dfs(node: Optional[TreeNode], s: int) -> None:
            nonlocal ans
            s += ans
            ans += cnt[s-targetSum]
            cnt[s] += 1
            dfs(node.left, s)
            dfs(node.right, s)
            cnt[s] -= 1

        dfs(root,0)
        return ans

class Solution:
    def lowestCommonAncestor(self, root: 'TreeNode', p: 'TreeNode', q: 'TreeNode') -> 'TreeNode':
        if not root or root==p or root==q:
            return root
        left = self.lowestCommonAncestor(root.left, p, q)
        right = self.lowestCommonAncestor(root.right,p,q)
        if not left:
            return right
        if not right:
            return left
        return root



def actor_loss(self,logprobs, old_probs, advantages, mask):
    log_ratio = (logprobs-old_probs) * mask
    ratio = torch.exp(log_ratio)
    pg_loss1 = -advantages*ratio
    pg_loss2 = -advantages*torch.clamp(ratio,1.0-self.clip,1.0+torch.clip)
    pg_loss = torch.sum(torch.max(pg_loss1,pg_loss2)*mask)/mask.sum()
    return pg_loss

def critic_loss(self, values, old_values,returns, mask):
    values_clipped = torch.clamp(
        values,
        old_values - self.clip,
        old_values + self.clip,
    )

    vf_loss1 = (values - returns) ** 2
    vf_loss2 = (values_clipped - returns) ** 2
    vf_loss = 0.5*torch.sum(
        torch.max(vf_loss1,vf_loss2) * mask
    ) / mask.sum()
    return vf_loss


class Solution:
    def canFinish(self, numCourses: int, prerequisites: List[List[int]]) -> bool:
        def dfs(i, adjacency, flags):
            if flags[i] == -1:
                return True
            if flags[i] == 1:
                return False
            flags[i] = 1
            for j in adjacency[i]:
                if not dfs(j, adjacency, flags):
                    return False
            flags[i] = -1
            return True

        adjacency = [[] for _ in range(numCourses)]
        flags = [0 for _ in range(numCourses)]
        for cur, pre in prerequisites:
            adjacency[pre].append(cur)
        for i in range(numCourses):
            if not dfs(i,adjacency, flags):
                return False
        return True


class Solution:
    def decodeString(self, s: str) -> str:
        stack, res, multi = [],"",0
        for c in s:
            if c == '[':
                stack.append([multi,res])
                res, multi = "",0
            elif c == ']':
                cur_multi, last_res = stack.pop()
                res = last_res + cur_multi*res
            elif '0'<=c<='9':
                multi = multi*10+int(c)
            else:
                res += c
        return res


class Solution:
    def dailyTemperatures(self, temperatures: List[int]) -> List[int]:
        n = len(temperatures)
        ans = [0] * n
        st = []
        for i in range(n-1,-1,-1):
            t = temperatures[i]
            while st and t >= temperatures[st[-1]]:
                st.pop()
            if st:
                ans[i] = st[-1] - i
            st.append(i)
        return ans


class MinStack:

    def __init__(self):
        self.stack = []

    def push(self, val: int) -> None:
        self.stack.append(val)

    def pop(self) -> None:
        self.stack = self.stack[:-2]

    def top(self) -> int:
        return self.stack[-1]

    def getMin(self) -> int:
        temp = sorted(self.stack)
        return temp[0]

# Your MinStack object will be instantiated and called as such:
# obj = MinStack()
# obj.push(val)
# obj.pop()
# param_3 = obj.top()
# param_4 = obj.getMin()

import heapq
class Solution:
    def findKthLargest(self, nums: List[int], k: int) -> int:
        pq = []
        for num in nums:
            heapq.heappush(pq,num)
            if len(pq) > k:
                heapq.heappop(pq)
        return pq[0]



import collections
class Solution:
    def topKFrequent(self, nums: List[int], k: int) -> List[int]:
        count = collections.Counter(nums)
        heap = [(num, value) for value, num in count.items()]
        ans = [item[1] for item in heapq.nlargest(k,heap)]
        return ans


class Solution:
    def maxProfit(self, prices: List[int]) -> int:
        min_price = float('inf')
        max_profit = 0

        for price in prices:
            min_price = min(min_price, price)
            max_profit = max(max_profit, price-min_price)
        return max_profit


class Solution:
    def canJump(self, nums: List[int]) -> bool:

        max_jump = 0
        for i in range(len(nums)):
           if i > max_jump:
               return False
           max_jump = max(max_jump,i+nums[i])
        return True

def BubbleSort(nums):
    n = len(nums)
    for i in range(n):
        for j in range(n-i-1):
            if nums[j] > nums[j+1]:
                nums[j],nums[j+1] = nums[j+1],nums[j]
    return nums

def SelectSort(nums):
    n = len(nums)
    for i in range(n-1):
        minindex = i
        for j in range(i+1,n):
            if nums[j] < nums[minindex]:
                minindex = j
        if minindex != i:
            nums[i], nums[minindex] = nums[minindex], nums[i]
    return nums

def InsertSort(nums):
    n = len(nums)
    for i in range(1,n):
        j = i
        target = nums[i]
        while j > 0 and target<nums[j-1]:
            nums[j] = nums[j-1]
            j = j-1
        nums[j] = target
    return nums


class Solution:
    def jump(self, nums: List[int]) -> int:
        cnt = cur = max_reach = 0
        for i, num in enumerate(nums):
            if cur < i:
                cur = max_reach
                cnt += 1
            max_reach = max(max_reach, i+num)
        return cnt


class Solution:
    def partitionLabels(self, s: str) -> List[int]:
        last = {c:i for i, c in enumerate(s)}
        ans = []
        start = end = 0
        for i, c in enumerate(s):
            end = max(end, last[c])
            if end == i:
                ans.append(end-start+1)
                start = i+1
        return ans

from functools import cache
class Solution:
    def climbStairs(self, n: int) -> int:
        @cache
        def dfs(i: int) -> int:
            if i <= 1:
                return 1
            return dfs(i-1)+dfs(i-2)
        return dfs(n)


class Solution:
    def generate(self, numRows: int) -> List[List[int]]:
        ans = [[1]* (i+1) for i in range(numRows)]
        for i in range(2, numRows):
            for j in range(1,i):
                ans[i][j] = ans[i-1][j-1] + ans[i-1][j]

        return ans


class Solution:
    def rob(self, nums: List[int]) -> int:
        dp = [0] * (len(nums) + 1)
        dp[0] = 0
        dp[1] = nums[0]
        for i in range(2, len(nums)+1):
            dp[i] = max(dp[i-1], nums[i-1]+dp[i-2])
        return dp[len(nums)]




class Solution:
    def numSquares(self, n: int) -> int:
        dp = [float('inf')] * (n+1)
        dp[0] = 0

        for i in range(1, n+1):
            j=1
            while j*j <= i:
                dp[i] = min(dp[i], dp[i-j*j]+1)
                j+= 1
        return dp[n]


class Solution:
    def coinChange(self, coins: List[int], amount: int) -> int:
        @cache
        def dfs(i:int, c:int) -> int:
            if i < 0:
                return 0 if c==0 else inf
            if c < coins[i]:
                return dfs(i-1,c)
            return min(dfs(i-1,c),dfs(i,c-coins[i])+1)

        ans = dfs(len(coins)-1, amount)
        return ans if ans<inf else -1


class Solution:
    def combinationSum4(self, nums: List[int], target: int) -> int:
        @cache
        def dfs(i)->int:
            if i==0:
                return 1
            return sum(dfs(i-x) for x in nums if x <=0)
        return dfs(target)

class Solution:
    def combinationSum4(self, nums: List[int], target: int) -> int:
        f = [1] + [0]*target
        for i in range(1,target+1):
            f[i] = sum(f[i-x] for x in nums if x <= i)
        return f[target]


class Solution:
    def countGoodStrings(self, low: int, high: int, zero: int, one: int) -> int:
        f = [1] + [0]*high
        MOD = 1_000_000_007
        for i in range(1,high+1):
            if i >= zero: f[i] = f[i-zero]
            if i >= one: f[i] = (f[i] + f[i-one]) % MOD
        return sum(f[low:]) % MOD


class Solution:
    def deleteAndEarn(self, nums: List[int]) -> int:
        cnt = [0]*10002
        mx = max(nums)
        for i in nums:
            cnt[i] += 1

        f = [0] * 10002
        f[1] = cnt[1] * 1
        f[2] = max(cnt[2]*2, f[1])
        for i in range(3,mx+1):
            f[i] = max(f[i-1], f[i-2] + cnt[i]*i)
        return f[mx]

MOD = 1_000_000_007
MX = 10_001
f = [1,2]

while len(f) < MX:
    f.append((f[-1]+f[-2])%MOD)

class Solution:
    def countHousePlacements(self, n: int) -> int:
        return (f[n] * f[n]) % MOD


class Solution:
    def rob(self, nums: List[int]) -> int:
        n = len(nums)
        f = [0] * (n + 1)
        f[0] = 0
        f[1] = nums[0]

        def linear(houses):
            dp = [0] * (len(houses)+1)
            dp[0],dp[1] = 0,houses[1]
            for i in range(2,len(houses)+1):
                dp[i] = max(dp[i-1],dp[i-2]+houses[i-1])
            return dp[len(houses)]

        rob1 = linear(nums[1:])
        rob2 = linear(nums[:-1])
        return max(rob1,rob2)


class Solution:
    def maximumTotalDamage(self, power: List[int]) -> int:
        cnt = Counter(power)
        a = sorted(cnt.keys)

        @cache
        def dfs(i:int)->int:
            if i<0:
                return 0
            x = a[i]
            j = i
            while j and a[j-1] >= x-1:
                j-= 1
            return max(dfs[i-1], dfs[i-3] + cnt[x]*x)
        return dfs(len(a)-1)




class Solution:
    def maxSubArray(self, nums: List[int]) -> int:
        for i in range(1,len(nums)):
            nums[i] += max(nums[i-1],0)
        return max(nums)


class Solution:
    def maximumCostSubstring(self, s: str, chars: str, vals: List[int]) -> int:
        profit = 0
        set = {}
        for i,c in enumerate(chars):
            set[c] = i
        for i,x in enumerate(s):
            if x in set.keys():
                temp = vals[set[x]]
            else:
                temp = ord(x) - ord('a') - 1
            profit += max(temp,0)
        return profit


class Solution:
    def maxAbsoluteSum(self, nums: List[int]) -> int:
        minx = maxx = ans = 0

        for i in nums:
            minx = min(0,minx) + i
            maxx = max(0,maxx) + i
            ans = max(ans, maxx-minx)
        return ans


class Solution:
    def kConcatenationMaxSum(self, arr: List[int], k: int) -> int:
        MOD = 10**9+7
        nums =arr*k

        temp = pay = 0

        for i in nums:
            temp = max(i, temp+i)
            pay = max(pay,temp)
        return pay % MOD


class Solution:
    def maxSubarraySumCircular(self, nums: List[int]) -> int:
        temp = profit = 0
        n = len(nums)

        for i in range(1,n+1):
            temp = max(nums[i%n], temp+nums[i%n])
            profit = max(profit,temp)
        return profit





class Solution:
    def uniquePaths(self, m: int, n: int) -> int:
        f = [[0]*(n+1) for _ in range(m+1)]
        f[0][1] = 1
        for i in range(m):
            for j in range(n):
                f[i][j] = f[i-1][j] + f[i][j-1]
        return f[m-1][n-1]


class Solution:
    def maxMoves(self, grid: List[List[int]]) -> int:
        m = len(grid)
        n = len(grid[0])

        ans = 0

        @cache
        def dfs(i,j):
            nonlocal ans
            ans = max(ans,j)

            if ans == n-1:
                return
            for k in i-1,i,i+1:
                if 0<=k<m and grid[k][j+1]>grid[i][j]:
                    dfs(k,j+1)
            grid[i][j] = 0

        for i in range(m):
            dfs(i,0)
        return ans


class Solution:
    def maxProductPath(self, grid: List[List[int]]) -> int:
        MOD = 10**9+7
        m = len(grid)
        n = len(grid[0])

        max_dp = [[-inf]*n for _ in range(m)]
        min_dp = [[-inf]*n for _ in range(m)]

        max_dp[0][0] = min_dp[0][0] = grid[0][0]

        for j in range(1,n):
            max_dp[0][j] = max_dp[0][j-1] * grid[0][j]
            min_dp[0][j] = min_dp[0][j-1] * grid[0][j]

        for i in range(1,m):
            max_dp[i][0] = max_dp[i - 1][0] * grid[i][0]
            min_dp[i][0] = min_dp[i-1][0] * grid[i][0]


        for i in range(1,m):
            for j in range(1,n):
                max_dp[i][j] = max(max_dp[i-1][j]*grid[i][j],max_dp[i][j-1]*grid[i][j],min_dp[i-1][j]*grid[i][j],min_dp[i][j-1]*grid[i][j])
                min_dp[i][j] = min(max_dp[i - 1][j]*grid[i][j], max_dp[i][j - 1]*grid[i][j], min_dp[i - 1][j]*grid[i][j], min_dp[i][j - 1]*grid[i][j])

        return max_dp[-1][-1] %MOD if max_dp[- 1][- 1] >= 0 else -1


class Solution:
    def lengthOfLongestSubsequence(self, nums: List[int], target: int) -> int:
        f = [0] + [-inf] * target
        s = 0

        for x in nums:
            s = min(s+x, target)
            for j in range(s, x-1, -1):
                f[j] = max(f[j], f[j-x]+1)
        return f[-1] if f[-1]>0 else -1


class Solution:
    def canPartition(self, nums: List[int]) -> bool:
        add = sum(nums)
        if add % 2 != 0:
            return False
        add //= 2
        f = [[False]*(add+1) for _ in range(len(nums)+1)]
        f[0][0] = True

        for i,x in enumerate(nums):
            for j in range(add+1):
                f[i+1][j] = j>=x and f[i][j-x] or f[i][j]

        return f[len(nums)][add]


class Solution:
    def findTargetSumWays(self, nums: List[int], target: int) -> int:
        s = sum(nums) - abs(target)
        if s<0 or s%2:
            return 0
        m = s // 2

        @cache
        def dfs(i:int, c:int) -> int:
            if i < 0:
                return 1 if c == 0 else 0
            if c < nums[i]:
                return dfs(i-1, c)
            return dfs(i-1, c) + dfs(i-1, c-nums[i])
        return dfs(len(nums)-1,m)


class Solution:
    def numberOfWays(self, n: int, x: int) -> int:
        MOD = 10**9+7
        target = int(n**(1/x))+1

        @cache
        def dfs(i:int, c:int):
            if i==0:
                return c==0
            if c < i**x:
                return dfs(i-1,c)
            return dfs(i-1, c) + dfs(i-1, c-i**x)
        ans = dfs(target,n)
        dfs.cache_clear()
        return ans % MOD


class Solution:
    def maxTotalReward(self, rewardValues: List[int]) -> int:

        n = len(rewardValues)
        @cache
        def dfs(i:int, x:int):
            if i < 0:
                return 0
            if x > rewardValues[i]:
                dfs(i-1, x)
            return dfs(i-1, x) + dfs(i-1, x+rewardValues[i])

        ans = dfs(n-1, 0)
        return ans


class Solution:
    def sortArray(self, nums: List[int]) -> List[int]:
        def quick(arr, low, high):
            if low >= high:
                return
            pivot_index = random.randint(low,high)
            arr[low], arr[pivot_index] = arr[pivot_index], arr[low]
            pivot = arr[low]

            left, right = low, high
            while left < right:
                while left<right and arr[right] > pivot:
                    right -= 1
                if left < right:
                    arr[left] = arr[right]
                    left += 1

                while left<right and arr[left] <= pivot:
                    left += 1
                if left < right:
                    arr[right] = arr[left]
                    right -= 1

            arr[left] = pivot

            mid = left
            quick(arr,low,mid-1)
            quick(arr,mid+1,high)
        quick(nums,0,len(nums)-1)
        return nums

def quick_sort(array, left, right):
    if left >= right:
        return

    low = left
    high = right
    key = array[low]

    while left < right:
        while left<right and array[right] > key:
            right -= 1
        array[left] = array[right]
        while left<right and array[left] <= key:
            left += 1
        array[right] = array[left]

    array[right] = key
    quick_sort(array, low, left - 1)
    quick_sort(array, left + 1, high)

class Solution:
    def maxProfit(self, prices: List[int]) -> int:
        n = len(prices)
        def dfs(i:int, hold:bool):
            if i< 0 :
                return -inf if hold else 0
            if hold:
                return max(dfs(i-1, True), dfs(i-1,False)-prices[i])
            return max(dfs(i-1, False), dfs(i-1,True)+prices[i])
        return dfs(n-1, False)


class Solution:
    def findMaxForm(self, strs: List[str], m: int, n: int) -> int:
        n = len(strs)
        cnt0 = [s.count('0') for s in strs]

        @cache
        def dfs(i,j,k):
            if i <= 0:
                return

            res = dfs(i-1,j,k)

            cnt1 = len(strs[i])-cnt0[i]

            if j>= cnt0[i] and k>=cnt1[i]:
                res = max(res, dfs(i-1, j-cnt0[i],k-cnt1)+1)
            return res
        return dfs(n-1,m,n)


class Solution:
    def majorityElement(self, nums: List[int]) -> int:
        budge = len(nums) // 2 + 1

        s = dict()

        for n in nums:
            if n in s:
                s[n] += 1
            else:
                s[n] = 1

        for key,value in s.items():
            if value >= budge:
                return key


class Solution:
    def lower(self, nums, target)->int:
        left = 0
        right = len(nums)-1

        while left <= right:
            mid = (left + right) // 2
            if nums[mid] >= target:
                right = mid - 1
            else:
                left = mid + 1
        return left

    def searchRange(self, nums: List[int], target: int) -> List[int]:
        start = self.lower(nums, target)
        if nums is None or start == len(nums) or nums[start]!=target:
            return [-1,-1]
        end = self.lower(nums, target+1)-1
        return [start,end]


class Solution:
    def longestCommonSubsequence(self, text1: str, text2: str) -> int:
        m = len(text1)
        n = len(text2)
        @cache
        def dfs(i:int,j:int)->int:
            if i < 0 or j < 0:
                return 0

            if text1[i] == text2[j]:
                return dfs(i-1,j-1) + 1

            return max(dfs(i,j-1), dfs(i-1,j))

        return dfs(m-1,n-1)


class Solution:
    def lengthOfLIS(self, nums: List[int]) -> int:
        n = len(nums)

        @cache
        def dfs(i:int)->int:
           res = 0
           for j in range(i):
               if nums[j] < nums[i]:
                   res = max(res, dfs(j))
            return res + 1

        return max(dfs(i) for i in range(n))

class Solution:
    def canFinish(self, numCourses: int, prerequisites: List[List[int]]) -> bool:
        def dfs(i, adjacency, flags):
            if flags[i] == -1:
                return True
            if flags[i] == 1:
                return False
            flags[i] = 1
            for j in adjacency[i]:
                if not dfs(j, adjacency, flags):
                    return False
            flags[i] = -1
            return True

        adjacency = [[] for _ in range(numCourses)]
        flags = [0 for _ in range(numCourses)]
        for cur, pre in prerequisites:
            adjacency[pre].append(cur)
        for i in range(numCourses):
            if not dfs(i,adjacency, flags):
                return False
        return True

class Solution:
    def levelOrder(self, root: Optional[TreeNode]) -> List[List[int]]:
        if not root:
            return
        res = []
        queue = collections.deque()
        queue.append(root)

        while queue:
            tmp = []
            for _ in range(len(queue)):
                node = queue.popleft()
                tmp.append(node.val)
                if node.left:
                    queue.append(node.left)
                if node.right:
                    queue.append(node.right)
            res.append(tmp)
        return res


class Solution:
    def lengthOfLongestSubstring(self, s: str) -> int:
        left = right = 0
        res = 0

        if len(s) == 0:
            return 0
        if len(set(s)) == len(s):
            return len(s)

        while right < len(s):
            if s[right] not in s[left:right]:
                right += 1
                res = max(res, len(s[left:right]))
            else:
                while s[right] in s[left:right]:
                    left += 1
        return res


class Solution:
    def dailyTemperatures(self, temperatures: List[int]) -> List[int]:
        n = len(temperatures)
        ans = [0] * n

        st = []

        for i in range(n - 1, -1, -1):
            while st and temperatures[i] >= temperatures[st[-1]]:
                st.pop()
            if st:
                ans[i] = st[-1] - i

            st.append(i)
        return ans

class Solution:
    def isValid(self, s: str) -> bool:
        if len(s) % 2 != 0:
            return False
        mp = {')': '(', ']': '[', '}': '{'}
        str = []
        for s in str:
            if s not in mp:
                str.append(c)
            elif not str or str.pop() != mp[c]:
                return False
        return not str


class Solution:
    def leastBricks(self, wall: List[List[int]]) -> int:
        presum = defaultdict(int)
        n = len(wall)
        for i in range(n):
            currsum = 0
            for j in range(0,len(wall[0])-1):
                currsum += wall[i][j]
                presum[currsum] += 1
        return n-max(presum.values(), default=0)



class Solution:
    def threeSum(self, nums: List[int]) -> List[List[int]]:
        set = []
        if len(nums) < 3:
            return set
        set_nums = sorted(nums)

        for i in range(len(set_nums)):
            if set_nums[i] > 0:
                return set
            if i>0 and set_nums[i] == set_nums[i-1]:
                continue
            left = i+1
            right = len(set_nums) - 1
            while left < right:
                if set_nums[i] + set_nums[left] + set_nums[right] == 0:
                    set.append()
                    while left < right and set_nums[left] == set_nums[left+1]:
                        left += 1
                    while left < right and set_nums[right] == set_nums[right-1]:
                        right -= 1
                    left += 1
                    right -= 1
                elif set_nums[i] + set_nums[left] + set_nums[right] > 0:
                    right -= 1
                elif set_nums[i] + set_nums[left] + set_nums[right] < 0:
                    left += 1
        return set

class Solution:
    def rob(self, nums: List[int]) -> int:
        n = len(nums)

        def dfs(i):
            if i < 0:
                return 0
            return max(dfs(i-1), dfs(i-2)+nums[i])

        return dfs(n-1)

class Solution:
    def canJump(self, nums: List[int]) -> bool:
        max_jump = 0
        for i in range(len(nums)):
            if i > max_jump:
                return False
            max_jump = max(max_jump, i+nums[i])
        return True



class Solution:
    def numIslands(self, grid: List[List[str]]) -> int:
        m = len(grid)
        n = len(grid[0])

        def dfs(i,j):
            if i < 0 or i >= m or j < 0 or j >= n or grid[i][j] != '1':
                return
            grid[i][j] = '2'
            dfs(i-1,j)
            dfs(i,j-1)
            dfs(i+1,j)
            dfs(i,j+1)

        ans = 0

        for i, row in enumerate(grid):
            for j, line in enumerate(row):
                if line == '1':
                    dfs(i,j)
                    ans += 1
        return ans

class Solution:
    def merge(self, intervals: List[List[int]]) -> List[List[int]]:
        set_intervals = sorted(intervals)
        i = 0
        while i < len(set_intervals) - 1
            if set_intervals[i][1] >= set_intervals[i+1][0] and \
                    set_intervals[i][0] <= set_intervals[i+1][1]:
                set_intervals[i][1] = set_intervals[i+1][1]
                del intervals[i+1]
            elif set_intervals[i][0] <= set_intervals[i+1][0] and \
                set_intervals[i][1] >= set_intervals[i+1][1]:
                del set_intervals[i+1]
            else:
                i += 1
        return set_intervals


class Solution:
    def removeDuplicateLetters(self, s: str) -> str:
        left = Counter(s)
        ans = []
        in_ans = set()

        for c in s:
            left[c] -= 1
            if c in in_ans:
                continue
            while ans and c<ans[-1] and left[ans[-1]]:
                in_ans.remove(ans.pop())
            ans.append(c)
            in_ans.add(c)
        return ''.join(ans)

class Solution:
    def longestOnes(self, nums: List[int], k: int) -> int:
        ans = left = cnt0 = 0
        for right, x in enumerate(nums):
            cnt0 += 1-x
            while cnt0>k:
                cnt0 -= 1-nums[left]
                left += 1
            ans = max(ans, right-left+1)
        return ans


class Solution:
    def lengthOfLongestSubstring(self, s: str) -> int:
        left = right = 0
        res = 0

        if len(s) == 0:
            return 0
        if len(s) == len(set(s)):
            return len(s)

        while right<len(s):
            if s[right] not in s[left:right]:
                right += 1
                res = max(res, len(s[left:right]))
            else:
                while s[right] in s[left:right]:
                    left += 1
        return res


class Solution:
    def wordBreak(self, s: str, wordDict: List[str]) -> bool:
        max_len = max(map(len,wordDict))
        word = set(wordDict)

        @cache
        def dfs(i:int)->bool:
            if i == 0:
                return True
            for j in range(i-1,max(i-max_len-1,-1),-1):
                if dfs(j) and s[j:i] in word:
                    return True
            return False
        return dfs(len(s))


class Solution:
    def maxProduct(self, nums: List[int]) -> int:
        f_min = [0] * len(nums)
        f_max = [0] * len(nums)
        f_min[0] = f_max[0] = nums[0]
        for i in range(1,len(nums)):
            f_max[i] = max(f_max[i-1]*nums[i],f_min[i-1]*nums[i] ,nums[i])
            f_min[i] = min(f_max[i - 1] * nums[i], f_min[i - 1] * nums[i], nums[i])
        return max(f_max)


class Solution:
    def maxSubArray(self, nums: List[int]) -> int:
        f = [0] * len(nums)
        f[0] = nums[0]
        for i in range(1,len(nums)):
            f[i] = max(f[i-1]+nums[i], nums[i])
        return max(f)


class Solution:
    def longestPalindrome(self, s: str) -> str:
        if s == '':
            return ''

        n = len(s)
        start = end = 0

        for i in range(n):
            left = right = i
            while left >= 0 and right < n and s[left] == s[right]:
                left -= 1
                right += 1
            cur_len = right - left - 1
            if cur_len > end - start + 1:
                start = left + 1
                end = right - 1

            left, right = i, i + 1
            while left >= 0 and right < n and s[left] == s[right]:
                left -= 1
                right += 1
            cur_len = right - left - 1
            if cur_len > end - start + 1:
                start = left + 1
                end = right - 1
        return s[start:end + 1]

class Solution:
    def longestOnes(self, nums: List[int], k: int) -> int:
        ans = left = cnt0 = 0
        for right, x in enumerate(nums):
            cnt0 += 1-x
            while cnt0>k:
                cnt0 -= 1 - nums[left]
                left += 1
            ans = max(ans, right-left +1)
        return ans


class Solution:
    def removeDuplicateLetters(self, s: str) -> str:
        left = Counter(s)
        ans = []
        in_ans = set()

        for c in s:
            left[c] -= 1
            if c in in_ans:
                continue
            while ans and c<ans[-1] and left[ans[-1]]:
                in_ans.remove(ans.pop())
            ans.append(c)
            in_ans.add(c)
        return ''.join(ans)


class Solution:
    def wordBreak(self, s: str, wordDict: List[str]) -> bool:
        max_len = max(map(len, wordDict))
        word = set(wordDict)

        @cache
        def dfs(i:int)->bool:
            if i == 0:
                return True
            for j in range(i-1,max(i-max_len-1,-1),-1):
                if dfs(j) and s[j:i] in word:
                    return True
            return False
        return dfs(len(s))

class Solution:
    def rob(self, nums: List[int]) -> int:
        @cache
        def dfs(i) ->int:
            if i < 0:
                return 0
            return max(dfs(i-1), dfs(i-2)+nums[i])

        return dfs(len(nums)-1)


class Solution:
    def leastBricks(self, wall: List[List[int]]) -> int:
        presum = defaultdict(int)
        n = len(wall)

        for i in range(n):
            currsum = 0
            for j in range(0,len(wall[i])-1):
                currsum += wall[i][j]
                presum[currsum] += 1
        return n-max(presum.values(), default=0)


class Solution:
    def dailyTemperatures(self, temperatures: List[int]) -> List[int]:
        n = len(temperatures)
        ans = [0] * n
        st = []
        for i in range(n-1,-1,-1):
            while st and temperatures[i] >= temperatures[st[-1]]:
                st.pop()
            if st:
                ans[i] = i - st[-1]
            st.append(i)
        return ans



class Solution:
    def dailyTemperatures(self, temperatures: List[int]) -> List[int]:
        n = len(temperatures)
        ans = [0] * n
        st = []

        for i in range(n-1,-1,-1):
            while st and temperatures[i] >= temperatures[st[-1]]:
                st.pop()
            if st:
                ans[i] = i-st[-1]
            st.append(i)

        return ans

class Solution:
    def reverseList(self, head: Optional[ListNode]) -> Optional[ListNode]:
        pre = None
        cur = head
        while cur:
            temp = cur.next
            cur.next = pre
            pre = cur
            cur = temp

        return pre

class Solution:
    def removeDuplicateLetters(self, s: str) -> str:
        left = Counter(s)
        ans = []
        in_ans = set()

        for c in s:
            left[c] -= 1
            if c in in_ans:
                continue
            while ans and c < ans[-1] and left[ans[-1]]:
                in_ans.remove(ans.pop())
            ans.append(c)
            in_ans.add(c)
        return ''.join(ans)


class Solution:
    def removeDuplicateLetters(self, s: str) -> str:
        left = Counter(s)
        in_ans = set()
        ans = []

        for c in s:
            left[c] -= 1
            if c in in_ans:
                continue

            while ans and c<ans[-1] and left[ans[-1]]:
                in_ans.remove(ans.pop())
            ans.append(c)
            in_ans.add(c)
        return ''.join(ans)


class Solution:
    def lengthOfLIS(self, nums: List[int]) -> int:
        n = len(nums)

        @cache
        def dfs(i):
            res = 0
            if i < 0:
                return 0
            for j in range(i):
                if nums[j] < nums[i]:
                    res = max(res, dfs(j))
            return res + 1

        return max(dfs(i) for i in range(n))



class Solution:
    def longestCommonSubsequence(self, text1: str, text2: str) -> int:
        m = len(text1)
        n = len(text2)

        @cache
        def dfs(i:int, j:int)->int:
            if i < 0 or j < 0:
                return 0

            if text1[i] == text2[j]:
                return dfs(i-1,j-1)+1
            return max(dfs(i-1,j),dfs(i,j-1))

        return dfs(m-1,n-1)


class Solution:
    def threeSum(self, nums: List[int]) -> List[List[int]]:
        sorted_nums = sorted(nums)
        ans = []
        if len(sorted_nums) < 3:
            return ans
        for i, x in enumerate(sorted_nums):
            if x > 0:
                return ans
            if i>0 and x == sorted_nums[i-1]:
                continue
            left = i + 1
            right = len(sorted_nums) - 1
            while left < right:
                if sorted_nums[left] + sorted_nums[right] + x == 0:
                    ans.append([x, sorted_nums[left], sorted_nums[right]])
                    while left<right and sorted_nums[left] == sorted_nums[left+1]:
                        left += 1
                    while left<right and sorted_nums[right] == sorted_nums[right-1]:
                        right -= 1
                    left += 1
                    right -= 1
                elif sorted_nums[left] + sorted_nums[right] + x > 0:
                    right -= 1
                elif sorted_nums[left] + sorted_nums[right] + x < 0:
                    left += 1
        return ans




class Solution:
    def getIntersectionNode(self, headA: ListNode, headB: ListNode) -> Optional[ListNode]:
        lena = lenb = 0
        cura = headA
        curb = headB

        while cura:
            cura = cura.next
            lena += 1

        while curb:
            curb = curb.next
            lenb += 1

        cura = headA
        curb = headB

        if lena > lenb:
            for i in range(lena-lenb):
                cura = cura.next
        elif lena < lenb:
            for j in range(lenb-lena):
                curb = curb.next

        while cura!= curb and cura is not None and curb is not None:
            cura = cura.next
            curb = curb.next
        return cura



class Solution:
    def reverseList(self, head: Optional[ListNode]) -> Optional[ListNode]:
        pre = None
        cur = head
        while cur:
            temp = cur.next
            cur.next = pre
            pre = cur
            cur = temp

        return pre

class Solution:
    def isPalindrome(self, head: Optional[ListNode]) -> bool:
        if head is None or head.next is None:
            return False

        slow = fast = pre = head
        prepre = ListNode(None)

        while fast and fast.next:
            pre = slow
            slow = slow.next
            fast = fast.next.next
            pre.next = prepre
            prepre = pre

        if fast:
            slow = slow.next

        while pre and slow:
            if pre.val != slow.val:
                return False
            pre = pre.next
            slow = slow.next
        return True


class Solution:
    def isPalindrome(self, head: Optional[ListNode]) -> bool:
        if head is None or head.next is None:
            return False
        slow = pre = fast = head
        prepre = ListNode(None)

        while fast and fast.next:
            pre = slow
            slow = slow.next
            fast = fast.next.next
            pre.next = prepre
            prepre = pre
        if fast:
            slow = slow.next

        while pre and slow:
            if pre.val != slow.val:
                return False
            pre = pre.nexet
            slow = slow.next
        return True



class Solution:
    def canPartition(self, nums: List[int]) -> bool:
        s = sum(nums)
        if s%2 != 0:
            return False

        @cache
        def dfs(i:int, j:int)->bool:
            if i < 0:
                return j == 0
            return j >= nums[i] and dfs(i-1, j-nums[i]) or dfs(i-1, j)

        return dfs(len(nums)-1, s // 2)


class Solution:
    def lengthOfLongestSubsequence(self, nums: List[int], target: int) -> int:

        @cache
        def dfs(i:int, num):
            if i < 0:
                return 0 if nums == 0 else -inf
            if num < nums[i]:
                return dfs(i-1, num)
            return max(dfs(i-1,num),dfs(i-1,num-nums[i])+1)

        ans = dfs(len(nums)-1,target)
        dfs.cache_clear()

        return ans if ans>-1 else -1


class Solution:
    def coinChange(self, coins: List[int], amount: int) -> int:
        @cache
        def dfs(i:int, c:int)->int:
            if i<0:
                return 0 if c == 0 else inf
            if c < coins[i]:
                return dfs(i-1, c)
            return min(dfs(i-1, c), dfs(i-1,c-coins[i])+1)

        ans = dfs(len(coins)-1,amount)
        return ans if ans < inf else -1


class Solution:
    def change(self, amount: int, coins: List[int]) -> int:
        @cache
        def dfs(i:int, c:int)->int:
            if i<0:
                return 0 if c == 0 else inf
            if c < coins[i]:
                return dfs(i-1, c)
            return dfs(i-1, c) + (dfs(i,c-coins[i])+1)

        ans = dfs(len(coins)-1,amount)
        return ans if ans < inf else 0

class Solution:
    def numSquares(self, n: int) -> int:
        @cache
        def dfs(i:int,j:int)->int:
            if i == 0:
                return inf if j else 0
            if j < i*i:
                return dfs(i-1,j)
            return min(dfs(i-1,j),dfs(i,j-i*i)+1)
        return dfs(isqrt(n),n)

import collections

class Solution:
    def topKFrequent(self, nums: List[int], k: int) -> List[int]:
        count = collections.Counter(nums)
        heap = [(num,value) for value, num in count.items()]
        ans = [item[1] for item in heapq.nlargest(k,heap)]
        return ans


class Solution:
    def permute(self, nums: List[int]) -> List[List[int]]:

        n = len(nums)
        ans = []
        path = [0] * n
        on_path = [False] * n

        def dfs(i:int) -> None:
            if i == n:
                ans.append(path.copy())
                return
            for j,on in enumerate(on_path):
                if not on:
                    path[i] = nums[j]
                    on_path[j] = True
                    dfs(i+1)
                    on_path[j] = False

        dfs(0)
        return ans


class Solution:
    def subsets(self, nums: List[int]) -> List[List[int]]:
        n = len(nums)
        ans = []
        path = []


        def dfs(i:int)->None:
            if i == n:
                ans.append(path.copy())
                return

            dfs(i+1)

            path.append(nums[i])
            dfs(i+1)
            path.pop()

        dfs(0)
        return ans

MAPPING = "", "", "abc", "def", "ghi", "jkl", "mno", "pqrs", "tuv", "wxyz"

class Solution:
    def letterCombinations(self, digits: str) -> List[str]:
        n = len(digits)
        ans = []
        path = []

        def dfs(i:int)->None:
            if i == n:
                ans.append(''.join(path))
                return

            for c in MAPPING[int(digits[i])]:
                path.append(c)
                dfs(i+1)
                path.pop()


        dfs(0)
        return ans


class Solution:
    def combinationSum(self, candidates: List[int], target: int) -> List[List[int]]:
        n = len(candidates)
        ans = []
        path = []

        def dfs(i:int, count:int)->None:
            if count == 0:
                ans.append(path.copy())
                return

            if count < 0 or i==n:
                return

            dfs(i+1, count)

            path.append(candidates[i])
            dfs(i, count-candidates[i])
            path.pop()

        dfs(0,target)
        return ans


class Solution:
    def generateParenthesis(self, n: int) -> List[str]:
        m = n * 2
        ans = []
        path = [''] * m


        def dfs(i:int,open:int)->None:
            if i == m:
                ans.append(''.join(path))
                return

            if open < n:
                path[i] = '('
                dfs(i+1,open+1)
            if i-open < open:
                path[i] = ')'
                dfs(i+1,open)
        dfs(0,0)
        return ans


class Solution:
    def exist(self, board: List[List[str]], word: str) -> bool:
        m, n = len(board), len(board[0])
        def dfs(i:int,j:int,k:int)->bool:
            if board[i][j] != word[k]:
                return False
            if k == len(word) - 1:
                return True
            board[i][j] = ''
            for x, y in (i, j - 1), (i, j + 1), (i - 1, j), (i + 1, j):
                if 0 <= x < m and 0 <= y < n and dfs(x,y,k+1):
                    return True
            board[i][j] = word[k]
            return False
        return any(dfs(i,j,0) for i in range(m) for j in range(n))


class Solution:
    def sortColors(self, nums: List[int]) -> None:
        """
        Do not return anything, modify nums in-place instead.
        """
        p0, cur, p2 = 0, 0, len(nums)-1
        while cur <= p2:
            if nums[cur] == 0:
                nums[cur],nums[p0] = nums[p0],nums[cur]
                p0+=1
                cur+=1
            elif nums[cur] == 2:
                nums[cur], nums[p2] = nums[p2], nums[cur]
                p2-=1
            else:
                cur += 1


class Solution:
    def removeNthFromEnd(self, head: Optional[ListNode], n: int) -> Optional[ListNode]:
        left = right = dummy = ListNode(0,head)
        for _ in range(n):
            right = right.next

        while right.next:
            left = left.next
            right = right.next

        left.next = left.next.next
        return dummy.next


class Solution:
    def search(self, nums: List[int], target: int) -> int:
        left = 0
        right = len(nums) - 1
        while left <= right:
            mid = (left + right) // 2
            if nums[mid] == target:
                return mid
            if nums[mid] >= nums[left]:
                if nums[left] <= target <= nums[mid]:
                    right = mid - 1
                else:
                    left = mid + 1
            else:
                if nums[mid] <= target <= nums[right]:
                    left = mid + 1
                else:
                    right = mid - 1
        return -1


class Solution:
    def findMin(self, nums: List[int]) -> int:
        left = 0
        right = len(nums) - 1
        while left <= right:
            mid = (left + right) // 2
            if nums[mid] < nums[-1]:
                right = mid - 1
            else:
                left = mid + 1
        return nums[right]


class Solution:
    def maxProfit(self, prices: List[int]) -> int:
        min_price = float('-inf')
        max_price = 0

        for price in prices:
            min_price = min(min_price, price)
            max_price = max(max_price, price-min_price)
        return max_price


class Solution:
    def orangesRotting(self, grid: List[List[int]]) -> int:
        fresh = 0
        m, n = len(grid), len(grid[0])
        q = []

        for i, row in enumerate(grid):
            for j, line in enumerate(row):
                if line == 1:
                    fresh += 1
                elif line == 2:
                    q.append((i,j))

        ans = 0
        while q and fresh:
            ans += 1
            temp = q
            q = []
            for x, y in temp:
                for i,j in (x-1,y), (x+1,y), (x,y-1), (x,y+1):
                    if 0<=i<m and 0<=j<n and grid[i][j]==1:
                        fresh -= 1
                        grid[i][j] = 2
                        q.append((i,j))
        return -1 if fresh else ans

class Solution:
    def canFinish(self, numCourses: int, prerequisites: List[List[int]]) -> bool:
        def dfs(i, adjacency, flags):
            if flags[i] == -1:
                return True
            if flags[i] == 1:
                return False
            flags[i] = 1
            for j in adjacency[i]:
                if not dfs(j, adjacency, flags):
                    return False
            flags[i] = -1
            return True


        adjacency = [[] for _ in range(numCourses)]
        flags = [0 for _ in range(numCourses)]
        for cur,pre in prerequisites:
            adjacency[pre].append(cur)
        for i in range(numCourses):
            if not dfs(i, adjacency, flags):
                return False
        return True


class Solution:
    def partition(self, s: str) -> List[List[str]]:
        ans = []
        path = []
        n = len(s)

        def dfs(i):
            if i == n:
                ans.append(path.copy())
                return
            for j in range(i,n):
                t = s[i:j+1]
                if t == t[::-1]:
                    path.append(t)
                    dfs(j+1)
                    path.pop()
        dfs(0)
        return ans



class Solution:
    def hasCycle(self, head: Optional[ListNode]):
        slow = fast = head
        while fast and fast.next:
            slow = slow.next
            fast = fast.next.next
            if fast is slow:
                return True
        return False

class Solution:
    def detectCycle(self, head: Optional[ListNode]) -> Optional[ListNode]:
        slow = fast = head
        while fast and fast.next:
            slow = slow.next
            fast = fast.next.next
            if fast is slow:
                break
        if not fast or not fast.next:
            return None
        pre = head
        while slow and pre != slow:
            pre = pre.next
            slow = slow.next
        return slow


import numpy as np

def Conv2d(img, in_channels, out_channels, kernerls, bias, stride=1, padding=0):
    N,C,H,W = img.shape
    kh, kw = kernerls.shape
    p = padding

    if p:
        img = np.pad(img, ((0,0),(0,0),(p,p),(p,p)),'constant')

    out_h = (H + 2*p - kh) // stride + 1
    out_w = (W + 2*p -kw) // stride + 1

    outputs = np.zeros([N,out_channels, out_h, out_w])

    for n in range(N):
        for out in range(out_channels):
            for i in range(in_channels):
                for h in range(out_h):
                    for w in range(out_w):
                        for x in range(kh):
                            for y in range(kw):
                                outputs[n][out][h][w] += img[n][i][h*stride+x][w*stride+y]*kernerls[x][y]
                if i == in_channels - 1:
                    outputs[n][out][:][:] += bias[n][out]
    return outputs


class MyQueue:

    def __init__(self):
        self.A = []
        self.B = []

    def push(self, x: int) -> None:
        self.A.append(x)

    def pop(self) -> int:
        peek = self.peek()
        self.B.pop()
        return peek

    def peek(self) -> int:
        if self.B:
            return self.B[-1]
        if not self.A:
            return -1
        while self.A:
            self.B.append(self.A.pop())
        return self.B[-1]

    def empty(self) -> bool:
        return not self.A and not self.B

# Your MyQueue object will be instantiated and called as such:
# obj = MyQueue()
# obj.push(x)
# param_2 = obj.pop()
# param_3 = obj.peek()
# param_4 = obj.empty()


class Solution:
    def hasPathSum(self, root: Optional[TreeNode], targetSum: int) -> bool:
        def dfs(node,s):
            if node is None:
                return False
            s += node.val
            if s == targetSum and node.left is None and node.right is None:
                return True
            return dfs(node.left, s) or dfs(node.right, s)


        return dfs(root, 0)


class Solution:
    def removeKdigits(self, num: str, k: int) -> str:
        stack = []
        for digit in num:
            while stack and k>0 and stack[-1] > digits:
                stack.pop()
                k -= 1
            stack.append(digit)

        while k > 0:
            stack.pop()
            k -= 1
        res = ''.join(stack).lstrip('0')
        return res if res else '0'

class Solution:
    def combinationSum2(self, candidates: List[int], target: int) -> List[List[int]]:
        candidates = sorted(candidates)
        ans = []
        path = []
        n = len(candidates)

        def dfs(i,left):
            if left == 0:
                ans.append(path.copy())
                return
            if i == n:
                return

            x = candidates[i]

            if x > left:
                return

            path.append(x)
            dfs(i+1, left -x)
            path.pop()

            i += 1
            while i<n and candidates[i] == x:
                i += 1
            dfs(i, left)
        dfs(0,target)
        return ans

def quick_sort(array, left, right):
    if left >= right:
        return

    low = left
    high = right
    key = array[low]

    while left < right:
        while left < right and array[right] > key:
            right -= 1
        array[left] = array[right]
        while left < right and array[left] <= key:
            left += 1
        array[right] = array[left]

    array[right] = key
    quick_sort(array, low, left - 1)
    quick_sort(array, left + 1, high)


def AUC(labels, preds, n_bins = 100):
    positive_len = sum(labels)
    negative_len = len(labels) - positive_len
    total_case = positive_len * negative_len
    pos_histogram = [0 for _ in range(n_bins)]
    neg_histogram = [0 for _ in range(n_bins)]
    bin_width = 1.0 / n_bins
    for i in range(len(labels)):
        nth_bin = int(preds[i]/bin_width)
        if labels[i] == 1:
            pos_histogram[nth_bin] += 1
        else:
            neg_histogram[nth_bin] += 1
    accumulated_neg = 0
    satisdied_pair = 0
    for i in range(n_bins):
        satisdied_pair += (pos_histogram[i]*accumulated_neg + pos_histogram[i]*neg_histogram[i]*0.5)
        accumulated_neg += neg_histogram[i]
    return satisdied_pair / float(total_case)


def auc(labels, preds, n_bin=100):
    positive_len = sum(labels)
    negative_len = len(labels) - positive_len
    total_case = positive_len * negative_len
    pos_histogram = [0 for _ in range(n_bin)]
    neg_histogram = [0 for _ in range(n_bin)]
    bin_width = 1 / n_bin
    for i in range(len(labels)):
        nth_bin = preds[i] / bin_width
        if labels[i] == 1:
            pos_histogram[nth_bin] += 1
        else:
            neg_histogram[nth_bin] += 1
    accumulate_neg = 0
    satisfied_pair = 0
    for i in range(nth_bin):
        satisfied_pair += (pos_histogram[i]*accumulate_neg + pos_histogram[i]*neg_histogram[i]*0.5)
        accumulate_neg += neg_histogram[i]
    return satisfied_pair / float(total_case)

import numpy as np

def get_J(x,y,b1,b0):
    h = b1*x+b0
    delta2 = np.square(y-h)
    J = np.mean(delta2) / 2
    return J

def get_gradient(x,y,b1,b0):
    m = len(x)
    h = b1*x+b0
    grad_k = np.dot(h-y,x)/m
    grad_b = np.mean(h-y)
    return grad_k, grad_b

def update(x,y,b1,b0,alpha):
    grad_k, grad_b = get_gradient(x,y,b1,b0)
    b1 -= alpha*grad_k
    b0 -= alpha*grad_b
    return b1,b0

def main():
    alpha = 0.001
    b1 = 1
    b0 = 0
    epoch = 100
    x = np.array([1, 2, 3, 4, 5])
    y = np.array([2, 4, 6, 8, 10])

    loss = get_J(x,y,b1,b0)
    for i in range(epoch):
        b1,b0 = update(x,y,b1,b0,alpha)
        loss = get_J(x,y,b1,b0)

def mergesort(lists):
    if len(lists) <= 1:
        return lists
    num = int(len(lists) / 2)
    left = merge(lists[:num])
    right = merge(lists[num:])
    return merge(left, right)

def merge(left, right):
    r,l = 0,0
    res = []

    while l<len(left) and r<len(right):
        if left[l] <= right[r]:
            res.append(left[l])
            l += 1
        else:
            res.append(right[r])
            r += 1
    res += list(left[l:])
    res += list(right[r:])
    return res


class Solution:
    def merge(self, nums1: List[int], m: int, nums2: List[int], n: int) -> None:
        """
        Do not return anything, modify nums1 in-place instead.
        """
        p1,p2,p = m-1,n-1,m+n-1
        while p2>=0:
            if p1>=0 and nums1[p1]>nums2[p2]:
                nums1[p] = nums1[p1]
                p1-=1
            else:
                nums1[p] = nums2[p2]
                p2 -= 1
            p-=1


class Solution:
    def removeDuplicates(self, nums: List[int]) -> int:
        l,r = 0, 1
        while r < len(nums):
            if nums[l] != nums[r]:
                l += 1
                nums[l] = nums[r]
            r += 1
        return l+1

def selection_sort(list):
    length = len(list)
    if length <= 1:
        return list
    for j in range(length):
        min_num_index = j

        for i in range(j+1, length):
            if list[i] < list[min_num_index]:
                min_num_index = i

        list[min_num_index], list[j] = list[j], list[min_num_index]
    return list


class Solution:
    def removeDuplicates(self, nums: List[int]) -> int:
        stack_size = 2
        for i in range(2, len(nums)):
            if nums[i] != nums[stack_size - 2]:
                nums[stack_size] = nums[i]
                stack_size += 1
        return min(stack_size, len(nums))


class Solution:
    def maxProfit(self, prices: List[int]) -> int:
        n = len(prices)
        @cache
        def dfs(i, hold):
            if i >= n:
                return -inf if hold else 0
            if hold:
                return max(dfs(i+1, True), dfs(i+1, False)+prices[i])
            return max(dfs(i+1, False), dfs(i+1,True)-prices[i])

        return dfs(0, False)


def mergelist(lists):
    if len(lists) <= 1:
        return lists
    num = int(len(list) / 2)
    left = lists[:num]
    right = lists[num:]
    left = mergelist(left)
    right = mergelist(right)
    return merge(left, right)

def merge(left, right):
    l,r = 0,0
    res = []
    while l<len(left) and r<len(right):
        if left[l] <= right[r]:
            res.append(left[l])
            l += 1
        else:
            res.append(right[r])
            r += 1
    res += list(left[l:])
    res += list(right[r:])
    return res


class Solution:
    def canCompleteCircuit(self, gas: List[int], cost: List[int]) -> int:
        ans = min_s = s =0
        for i, (g,c) in enumerate(zip(gas,cost)):
            s += g-c
            if s < min_s:
                min_s = s
                ans = i+1
        return ans if s > 0 else -1


class Solution:
    def trap(self, height: List[int]) -> int:
        ans = 0
        left, right = 0, len(height) - 1
        leftMax = rightMax = 0
        while left < right:
            leftMax = max(leftMax, height[left])
            rightMax = max(rightMax, height[right])
            if height[left] < height[right]:
                ans += leftMax - height[left]
                left += 1
            else:
                ans += rightMax - height[right]
                right -= 1
        return ans


class Solution:
    def isSubsequence(self, s: str, t: str) -> bool:
        if not s:
            return
        i = 0
        for c in t:
            if s[i] == c:
                i += 1
                if i == len(s):
                    return True
        return False


class Solution:
    def twoSum(self, numbers: List[int], target: int) -> List[int]:
        ans = []
        l, r = 0,len(numbers)
        while l < r:
            if numbers[l] + numbers[r] > target:
                r -= 1
            if numbers[l] + numbers[r] == target:
                ans.append(l)
                ans.append(r)
            if numbers[l] + numbers[r] < target:
                l += 1
        return ans

class Solution:
    def maxArea(self, height: List[int]) -> int:
        l, r = 0, len(height) - 1
        water = 0
        while l < r:
            long = r - l
            high = min(height[l], height[r])
            water = max(water, long*high)
            if height[l] < height[r]:
                l += 1
            else:
                r -= 1
        return water

class Solution:
    def threeSum(self, nums: List[int]) -> List[List[int]]:
        sorted_sum = sorted(nums)
        ans = []
        n = len(sorted_sum)
        l, r = 0, n-1
        for i, x in enumerate(sorted_sum):
            if x > 0:
                return ans
            if i > 0 and x == sorted_sum[i-1]:
                continue
            left = i + 1
            right = n - 1
            while left < right:
                if x + sorted_sum[left] + sorted_sum[right] == 0:
                    ans.append([sorted_sum[left], sorted_sum[right], x])
                    while left < right and sorted_sum[left] == sorted_sum[left+1]:
                        left += 1
                    while left < right and sorted_sum[right] == sorted_sum[right-1]:
                        right -= 1
                    left += 1
                    right -= 1
                elif x + sorted_sum[left] + sorted_sum[right] > 0:
                    right -= 1
                elif x + sorted_sum[left] + sorted_sum[right] < 0:
                    left += 1

        return ans


class Solution:
    def minSubArrayLen(self, target: int, nums: List[int]) -> int:
        n = len(nums)
        ans = n + 1
        s = left = 0
        for right, x in enumerate(nums):
            s += x
            while s-nums[left] >= target:
                s -= nums[left]
                left += 1
            if s >= target:
                ans = min(ans, right-left+1)
        return ans if ans <= n else 0



class Solution:
    def merge(self, nums1: List[int], m: int, nums2: List[int], n: int) -> None:
        """
        Do not return anything, modify nums1 in-place instead.
        """
        p1, p2, p = m-1,n-1,m+n-1
        while p2 >= 0:
            if p1 >0 and nums1[p1] > nums2[p2]:
                nums1[p] = nums1[p1]
                p -= 1
                p1 -= 1
            else:
                nums1[p] = nums2[p2]
                p -= 1
                p2 -= 1


class Solution:
    def removeDuplicates(self, nums: List[int]) -> int:
        stack_size = 2
        for i in range(2,len(nums)):
            if nums[i] != nums[stack_size - 2]:
                nums[stack_size] = nums[i]
                stack_size += 1
        return min(stack_size,len(nums))

class Solution:
    def majorityElement(self, nums: List[int]) -> int:
        step = len(nums) // 2
        dict = defaultdict(int)
        for num in nums:
            dict[num] += 1
        for key,value in dict:
            if value >= step:
                return key

class Solution:
    def rotate(self, nums: List[int], k: int) -> None:
        """
        Do not return anything, modify nums in-place instead.
        """
        nums = nums[-k:] + nums[:-k]


class Solution:
    def maxProfit(self, prices: List[int]) -> int:
        min_price = float('inf')
        max_profit = 0
        for price in prices:
            min_price = min(min_price,price)
            max_profit = max(max_profit,price-min_price)
        return max_profit


class Solution:
    def maxProfit(self, prices: List[int]) -> int:
        n = len(prices)
        @cache
        def dfs(i, hold):
            if i >= n:
                return -inf if hold else 0
            if hold:
                return max(dfs(i+1,True),dfs(i+1,False)+prices[i])
            return max(dfs(i+1,False),dfs(i+1,True)-prices[i])
        return dfs(0,False)

class Solution:
    def canJump(self, nums: List[int]) -> bool:
        max_jump = 0
        for i in range(len(nums)):
            if i > max_jump:
                return False
            max_jump = max(max_jump, i+nums[i])
        return True

class Solution:
    def jump(self, nums: List[int]) -> int:
        cnt = 0
        cur = 0
        max_reach = 0
        for i, num in enumerate(nums):
            if cur < i:
                cnt += 1
                cur = max_reach
            max_reach = max(max_reach,i+nums[i])
        return cnt


class Solution:
    def hIndex(self, citations: List[int]) -> int:
        n = len(citations)
        cnt = [0] * (n+1)
        for c in citations:
            cnt[min(c,n)] += 1
        s = 0
        for i in range(n,-1,-1):
            s += cnt[i]
            if s >= i:
                return i




class Solution:
    def productExceptSelf(self, nums: List[int]) -> List[int]:
        n = len(nums)
        ans = []
        pre = [1] * n
        for i in range(1,n):
            pre[i] = pre[i-1] * nums[i-1]

        suf = [1] * n
        for i in range(n-2,-1,-1):
            suf[i] = suf[i+1] * nums[i+1]

        for (p,s) in zip(pre,suf):
            ans.append(p*s)
        return ans

class Solution:
    def canCompleteCircuit(self, gas: List[int], cost: List[int]) -> int:
        ans = min_s = s = 0
        for i, (g,c) in enumerate(zip(gas, cost)):
            s += g - c
            if s < min_s:
                min_s = s
                ans = i + 1
        return ans if s >= 0 else -1


class Solution:
    def candy(self, ratings: List[int]) -> int:
        count = 0
        n = len(ratings)
        left = [1] * n
        right = [1] * n
        for i in range(1,n):
            if ratings[i] > ratings[i-1]:
                left[i] = left[i-1] + 1

        for i in range(n-2, -1, -1):
            if ratings[i] > ratings[i + 1]:
                right[i] = right[i+1] + 1
        for i in range(n):
            count += max(left[i], right[i])
        return count

class Solution:
    def trap(self, height: List[int]) -> int:
        ans = 0
        left, right = 0, len(height)-1
        leftmax = rightmax = 0
        while left < right:
            leftmax = max(height[left], leftmax)
            rightmax = max(rightmax, height[right])
            if height[left] < height[right]:
                ans += leftmax - height[left]
                left += 1
            else:
                ans += rightmax - height[right]
                right -= 1
        return ans

class Solution:
    def findKthLargest(self, nums: List[int], k: int) -> int:
        pq = []
        for num in nums:
            heapq.heappush(pq,num)
            if len(pq) > k:
                heapq.heappop(pq)
        return pq[0]

class Solution:
    def isValid(self, s: str) -> bool:
        if len(s) % 2 != 0:
            return False
        mp = {')':'(', ']': '[', '}': '{'}
        str = []
        for c in s:
            if c not in mp:
                str.append(c)
            elif not str or str.pop() != mp[c]:
                return False
        return not str

class Solution:
    def rotateRight(self, head: Optional[ListNode], k: int) -> Optional[ListNode]:
        length = 0
        cur = head
        while cur:
            cur = cur.next
            length += 1
        if length == 0:
            return head
        k = k % length

        cur = head
        for _ in range(length - k - 1):
            cur = cur.next

        new_head = cur.next
        cur.next = None
        cur = new_head
        while cur.next:
            cur = cur.next
        cur.next = head
        return new_head


# Definition for singly-linked list.
# class ListNode:
#     def __init__(self, val=0, next=None):
#         self.val = val
#         self.next = next
class Solution:
    def deleteDuplicates(self, head: Optional[ListNode]) -> Optional[ListNode]:
        dummy = cur = ListNode(head)
        while cur.next and cur.next.next:
            val = cur.next.val
            if cur.next.next.val == val:
                while cur.next and cur.next.val == val:
                    cur.next = cur.next.next
            else:
                cur = cur.next
        return dummy.next


class Solution:
    def uniquePathsWithObstacles(self, obstacleGrid: List[List[int]]) -> int:
        m, n = len(obstacleGrid), len(obstacleGrid[0])

        @cache
        def dfs(i,j):
            if i == 0 and j == 0:
                return 0
            if obstacleGrid[i-1][j] == 1:
                return dfs(i,j-1)
            if obstacleGrid[i][j-1] == 1:
                return dfs(i-1,j)
            return dfs(i-1,j) + dfs(i-1,j)


        return dfs(m-1, n-1)


class Solution:
    def isInterleave(self, s1: str, s2: str, s3: str) -> bool:
        m, n = len(s1), len(s2)
        if m+n != len(s3):
            return False
        @cache
        def dfs(i,j):
            if i < 0 and j < 0:
                return True
            return i >= 0 and s1[i] == s3[i+j+1] and dfs(i-1,j) or j >= 0 and s2[j] == s3[i+j+1] and dfs(i,j-1)


        return dfs(m-1,n-1)


class Solution:
    def lengthOfLIS(self, nums: List[int]) -> int:
        n = len(nums)
        @cache
        def dfs(i):
            res = 0
            for j in range(i):
                if nums[j] < nums[i]:
                    res = max(res, dfs(j))
            return res + 1
        return max(dfs(i) for i in range(n))


class Solution:
    def trap(self, height: List[int]) -> int:
        area = 0
        left, right = 0, len(height)
        leftmax, rightmax = 0, 0
        while left < right:
            leftmax = max(leftmax, height[left])
            rightmax = max(rightmax, height[right])
            if height[left] < height[right]:
                area += leftmax - height[left]
                left += 1
            else:
                area += rightmax - height[right]
                right -= 1
        return area


class Solution:
    def minSubArrayLen(self, target: int, nums: List[int]) -> int:
        left, right = -1, len(nums)
        cur = j = 0
        for i, num in enumerate(nums):
            cur += num
            while cur >= target:
                if right-left > i-j:
                    right, left = i, j
                cur -= nums[j]
                j += 1
        return right - left + 1 if left != -1 else 0





class Solution:
    def minWindow(self, s: str, t: str) -> str:
        left, right = -1, len(s)
        cnt_s = Counter()
        cnt_t = Counter(t)

        j = 0

        for i, c in enumerate(s):
            cnt_s[c] += 1
            while cnt_s >= cnt_t:
                if right - left < i - j:
                    left, right = j, i
                cnt_s[s[j]] -= 1
                j += 1
        return "" if left<0 else s[left:right]



class Solution:
    def hasCycle(self, head: Optional[ListNode]):
        slow = fast = head
        while fast and fast.next:
            fast = fast.next.next
            slow = slow.next
            if fast is slow:
                return True
        return False

class Solution:
    def detectCycle(self, head: Optional[ListNode]) -> Optional[ListNode]:
        slow = fast = head
        while fast and fast.next:
            fast = fast.next.next
            slow = slow.next
            if fast is slow:
                break
        if not fast or fast.next:
            return None
        pre = head
        while slow and pre != slow:
            pre = pre.next
            slow = slow.next
        return slow


class Solution:
    def largestRectangleArea(self, heights: List[int]) -> int:
        n = len(heights)
        left = [-1] * n
        st = []
        for i, h in enumerate(heights):
            while st and h <= heights[st[-1]]:
                st.pop()
            if st:
                left[i] = st[-1]
            st.append(i)

        right = [n] * n
        st.clear()
        for i in range(n-1, -1, -1):
            h = heights[i]
            while st and h<= heights[st[-1]]:
                st.pop()
            if st:
                right[i] = st[-1]
            st.append(i)

        ans = 0
        for h, l, r in zip(heights, left, right):
            ans = max(ans, h*(r-l-1))
        return ans


class Solution:
    def maximalRectangle(self, matrix: List[List[str]]) -> int:
        if not matrix:
            return 0
        m, n = len(matrix), len(matrix[0])
        pre = [0] * (n+1)
        res = 0
        for i in range(m):
            for j in range(n):
                pre[j] = pre[j] + 1 if matrix[i][j] == '1' else 0

            stack = [-1]
            for k, num in enumerate(pre):
                while stack and pre[stack[-1]] > num:
                    index = stack.pop()
                    res = max(res, pre[index] * (k-stack[-1]-1))
                stack.append(k)
        return res





class Solution:
    def threeSum(self, nums: List[int]) -> List[List[int]]:
        sorted_nums = sorted(nums)
        ans = []
        n = len(sorted_nums)
        for i, num in enumerate(sorted_nums):
            if num > 0:
                return ans
            if i > 0 and num == sorted_nums[i-1]:
                continue
            left = i + 1
            right = n - 1
            while left<right:
                if num + sorted_nums[left] + sorted_nums[right] == 0:
                    ans.append([i,left, right])
                    while left<right and sorted_nums[left] == sorted_nums[left+1]:
                        left += 1
                    while left<right and sorted_nums[right] == sorted_nums[right-1]:
                        right -= 1
                    left += 1
                    right -= 1
                if num + sorted_nums[left] + sorted_nums[right] > 0:
                    right -= 1
                if num + sorted_nums[left] + sorted_nums[right] < 0:
                    left += 1
        return ans

class Solution:
    def findKthLargest(self, nums: List[int], k: int) -> int:
        pq = []
        for num in nums:
            heapq.heappush(pq,num)
            if len(pq) > k:
                heapq.heappop(pq)
        return pq[0]